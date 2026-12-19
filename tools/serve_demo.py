"""为 VideoSenti 交互演示提供本地 PyTorch 实时推理服务。"""
import argparse
import base64
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
import traceback
import urllib.parse

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
CORE_DIR = ROOT / "core"
if str(CORE_DIR) not in sys.path:
    sys.path.insert(0, str(CORE_DIR))

from model import Model
from options import resolve_device
import utils

ACT_THRESH_CAS = np.arange(0, 0.25, 0.025)
ACT_THRESH_AGNOSTIC = np.arange(0.4, 0.75, 0.025)

CURATED_META = {
    "TearsOfSteel_DualPolarity_Demo": {"tag": "电影实测 · 双极性", "note": "开源电影《Tears of Steel》(CC-BY 3.0) 110s 连续片段：前半段冲突负面 + 后半段运河对话正面"},
    "283_CMU_MOSEI_LHC7ZKJy4Zw": {"tag": "原片 · 民权访谈", "note": "含真实原片与原声（B=0.569 显著高于 A=0.413，#5 最佳 tIoU 0.899）"},
    "350_CMU_MOSEI_c805Td8A_Ek": {"tag": "原片 · 大学科技", "note": "含真实原片与原声（#2 正向片段 tIoU 0.839）"},
    "180_CMU_MOSEI_x2n19Cn96aw": {"tag": "原片 · 回应拒信", "note": "含真实原片与原声（#7 正向片段边界偏差对比）"},
    "286_CMU_MOSEI_-ri04Z7vwnc": {"tag": "原片 · 失败诊断", "note": "含真实原片与原声（负向标注极性错检诊断案例）"},
    "149_Ekman6_fear_642": {"tag": "双极性最佳", "note": "原片：正负双极性示例（负 #1 tIoU 0.874，正 #8 tIoU 0.630）"},
    "290_Ekman6_sadness_1588": {"tag": "双极性转折", "note": "原片：前半段负向转后半段正向（正 tIoU 0.819 / 0.613）"},
    "131_Ekman6_sadness_1483": {"tag": "超600步救活", "note": "原片：386.9s 超 600 步视频 A=0.000 / C=0.000 → B=0.479"},
    "252_VideoEmotion8_Fear_318": {"tag": "长视频跨块2", "note": "纯特征：344.9s 超 600 步视频 A=0.000 / C=0.000 → B=0.318"},
    "96_Ekman6_fear_731": {"tag": "Top-3 满命中", "note": "原片：三段负向标注（tIoU 0.610）"},
    "281_CMU_MOSEI_Q5fZk_jPjBI": {"tag": "真人演讲高分", "note": "原片：CMU-MOSEI 贷款讲解（tIoU 0.667，仅 17 候选）"},
    "294_CMU_MOSEI_wznRBN1fWj4": {"tag": "超长双极性", "note": "纯特征：630.6s 超 600 步双极性 CMU-MOSEI 视频"},
    "343_CMU_MOSEI_uxHBEfIhY-E": {"tag": "双极性演讲", "note": "纯特征：287.2s 正+负双极性 CMU-MOSEI 视频"},
    "64_CMU_MOSEI_ShgrdU9WAJE": {"tag": "阈值诊断 · 64", "note": "纯特征：默认 class_th=0.5 仅检出负向（p=0.273 被截断）；调低至 0.25 开放正向通道"},
}


def sha256_file(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as weights_file:
        for chunk in iter(lambda: weights_file.read(8 << 20), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def align_modalities(rgb, logmfcc, img):
    """按 core/senti_features.py 的规则对齐视频、音频和人脸特征。"""
    rgb = np.asarray(rgb, dtype=np.float32)
    logmfcc = np.asarray(logmfcc, dtype=np.float32)
    img = np.asarray(img, dtype=np.float32)
    if rgb.ndim != 2 or rgb.shape[1] != 1024:
        raise ValueError(f"rgb must have shape [T, 1024], got {rgb.shape}")
    if logmfcc.ndim != 2 or logmfcc.shape[1] != 60:
        raise ValueError(f"logmfcc must have shape [32*T, 60], got {logmfcc.shape}")
    if img.ndim != 2 or img.shape[1] != 256:
        raise ValueError(f"img must have shape [T, 256], got {img.shape}")

    t_steps = min(len(rgb), len(logmfcc) // 32, len(img))
    if t_steps < 1:
        raise ValueError("Aligned sequence length is 0")
    if not (np.isfinite(rgb).all() and np.isfinite(logmfcc).all() and np.isfinite(img).all()):
        raise ValueError("Non-finite feature values")
    rgb = rgb[:t_steps]
    logmfcc = logmfcc[: t_steps * 32].reshape(t_steps, 32, 60)
    logmfcc = (logmfcc + 50.0) / 80.0
    img = img[:t_steps]
    return rgb, logmfcc, img, t_steps


def decode_proposals(vid_score, cas_sigmoid_fuse, fps, num_segments, scale=24,
                     class_th=0.5, nms_thresh=0.5, duration_penalty=False):
    """按 core/test_all.py 的规则解码候选片段，可选用时长惩罚重新排序。"""
    agnostic_score = 1.0 - cas_sigmoid_fuse[:, :, -1].unsqueeze(2)
    cas_fg = cas_sigmoid_fuse[:, :, :-1]
    class_scores = vid_score[0].detach().cpu().numpy()

    class_ids = np.where(class_scores >= class_th)[0]
    if len(class_ids) == 0:
        class_ids = np.array([int(np.argmax(class_scores))])

    cas_pred = cas_fg[0].detach().cpu().numpy()[:, class_ids].reshape(num_segments, -1, 1)
    cas_pred_up = utils.upgrade_resolution(cas_pred, scale)

    agnostic_exp = (
        agnostic_score.expand((-1, -1, 2))[0].detach().cpu().numpy()[:, class_ids]
        .reshape(num_segments, -1, 1)
    )
    agnostic_up = utils.upgrade_resolution(agnostic_exp, scale)

    proposals_by_class = {}
    # 按类别响应阈值分别生成候选片段。
    for threshold in ACT_THRESH_CAS:
        class_response = cas_pred_up.copy()
        class_response[np.where(class_response[:, :, 0] < threshold)] = 0
        active_indices = [np.where(class_response[:, c, 0] > 0) for c in range(len(class_ids))]
        proposals = utils.get_proposal_oic(
            active_indices, class_response, class_scores, class_ids,
            scale, num_segments, fps, num_segments
        )
        for group in proposals:
            class_id = group[0][0]
            proposals_by_class.setdefault(class_id, []).extend(group)

    # 再按前景响应划分片段，仍用各类别响应计算分数。
    for threshold in ACT_THRESH_AGNOSTIC:
        class_response = cas_pred_up.copy()
        active_foreground = agnostic_up.copy()
        active_foreground[np.where(active_foreground[:, :, 0] < threshold)] = 0
        active_indices = [np.where(active_foreground[:, c, 0] > 0) for c in range(len(class_ids))]
        proposals = utils.get_proposal_oic(
            active_indices, class_response, class_scores, class_ids,
            scale, num_segments, fps, num_segments
        )
        for group in proposals:
            class_id = group[0][0]
            proposals_by_class.setdefault(class_id, []).extend(group)

    final_proposals = []
    for class_id, class_proposals in proposals_by_class.items():
        final_proposals.extend(utils.nms(class_proposals, thresh=nms_thresh))

    parsed = utils.result2json(final_proposals)
    if duration_penalty:
        for item in parsed:
            duration_s = max(0.0, float(item["segment"][1]) - float(item["segment"][0]))
            item["score"] = float(item["score"]) - 0.1 * math.log(max(1.0, duration_s / 15.0))
    else:
        for item in parsed:
            item["score"] = float(item["score"])

    parsed.sort(key=lambda x: -x["score"])
    return parsed, class_scores, class_ids


def compute_diag_tiou(gt_anns, top_preds):
    if not gt_anns:
        return None
    best_overlaps = []
    for ann in gt_anns:
        gt_start, gt_end = map(float, ann["segment"])
        best_tiou = 0.0
        for det in top_preds:
            if det["label"] != ann["label"]:
                continue
            pred_start, pred_end = map(float, det["segment"])
            intersection = max(0.0, min(gt_end, pred_end) - max(gt_start, pred_start))
            union = (gt_end - gt_start) + (pred_end - pred_start) - intersection
            if union > 0:
                best_tiou = max(best_tiou, intersection / union)
        best_overlaps.append(best_tiou)
    return float(np.mean(best_overlaps)) if best_overlaps else 0.0


class InferenceEngine:
    def __init__(self, weights_path, data_dir, device_name="auto"):
        self.weights_path = Path(weights_path).resolve()
        self.data_dir = Path(data_dir).resolve()
        self.device = resolve_device(device_name)
        self.lock = threading.Lock()
        self.gpu_name = torch.cuda.get_device_name(0) if self.device.type == "cuda" else "CPU"

        t0 = time.perf_counter()
        self.weight_sha256 = sha256_file(self.weights_path)
        self.net = Model(1024, 2, 8).to(self.device)
        self.net.cls_module.audio_context = "continuous"
        state = torch.load(self.weights_path, map_location="cpu", weights_only=True)
        self.net.load_state_dict(state)
        self.net.eval()
        self.load_s = time.perf_counter() - t0
        self.params = sum(p.numel() for p in self.net.parameters())

        self.fps_dict = {}
        fps_file = self.data_dir / "fps_dict.json"
        if fps_file.is_file():
            self.fps_dict = json.loads(fps_file.read_text(encoding="utf-8"))

        self.gt_db = {}
        gt_file = self.data_dir / "gt.json"
        if gt_file.is_file():
            self.gt_db = json.loads(gt_file.read_text(encoding="utf-8")).get("database", {})

        self.available_videos = self._scan_available()
        print(
            f"[VideoSenti] Loaded model ({self.params:,} params, sha256={self.weight_sha256[:12]}) "
            f"on {self.gpu_name} in {self.load_s:.2f}s; ready test videos: {len(self.available_videos)}",
            flush=True,
        )

    def _scan_available(self):
        base = self.data_dir / "features" / "test"
        rgb_dir = base / "rgb"
        if not rgb_dir.is_dir():
            return []
        vids = []
        for p in sorted(rgb_dir.glob("*.npy")):
            vid = p.stem
            if (base / "logmfcc" / f"{vid}.npy").is_file() and (base / "img" / f"{vid}.npy").is_file():
                vids.append(vid)
        return vids

    def info(self):
        self.available_videos = self._scan_available()
        curated = []
        for vid in CURATED_META:
            if vid in self.available_videos:
                curated.append({"video": vid, **CURATED_META[vid]})
        for vid in self.available_videos:
            if vid not in CURATED_META:
                curated.append({"video": vid, "tag": "测试样本", "note": "本地三模态特征就绪"})
        return {
            "status": "ready",
            "device": str(self.device),
            "gpu_name": self.gpu_name,
            "params": self.params,
            "weight_file": self.weights_path.name,
            "weight_sha256": self.weight_sha256,
            "load_s": round(self.load_s, 3),
            "available_videos": self.available_videos,
            "curated": curated,
        }

    def infer_arrays(self, rgb, logmfcc, img, fps, video_name="custom_upload",
                     audio_context="continuous", scale=24, class_th=0.5,
                     nms_thresh=0.5, duration_penalty=False, top_k=10, gt_anns=None):
        if audio_context not in ("continuous", "legacy"):
            raise ValueError("audio_context must be 'continuous' or 'legacy'")
        scale = int(scale)
        if scale not in (1, 4, 24):
            raise ValueError("scale must be 1, 4, or 24")
        class_th = float(class_th)
        nms_thresh = float(nms_thresh)
        top_k = max(1, min(50, int(top_k)))
        fps = float(fps)
        if not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Invalid fps: {fps}")

        aligned_rgb, aligned_audio, aligned_faces, num_segments = align_modalities(rgb, logmfcc, img)

        with self.lock:
            self.net.cls_module.audio_context = audio_context
            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)
                torch.cuda.synchronize(self.device)
            forward_start = time.perf_counter()
            with torch.no_grad():
                tensors = [
                    torch.from_numpy(aligned_rgb).unsqueeze(0).to(self.device),
                    torch.from_numpy(aligned_audio).unsqueeze(0).to(self.device),
                    torch.from_numpy(aligned_faces).unsqueeze(0).to(self.device),
                ]
                vid_score, cas_sigmoid_fuse, _, _ = self.net(tensors)
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
            forward_ms = (time.perf_counter() - forward_start) * 1000.0
            peak_mb = (
                torch.cuda.max_memory_allocated(self.device) / (1024 ** 2)
                if self.device.type == "cuda"
                else 0.0
            )

            decode_start = time.perf_counter()
            parsed, score_np, pred_ids = decode_proposals(
                vid_score, cas_sigmoid_fuse, fps, num_segments,
                scale=scale, class_th=class_th, nms_thresh=nms_thresh,
                duration_penalty=bool(duration_penalty),
            )
            decode_ms = (time.perf_counter() - decode_start) * 1000.0

            cas_np = cas_sigmoid_fuse[0].detach().cpu().numpy()  # 形状为 [T, 3]，依次为负向、正向和背景响应。

        step_s = 16.0 / fps
        duration_s = num_segments * step_s
        # 曲线最多采样 360 个点，减少网页绘制开销。
        stride = max(1, math.ceil(num_segments / 360))
        sample_indices = np.arange(0, num_segments, stride)
        curve = {
            "times": [round(float(i * step_s), 3) for i in sample_indices],
            "neg": [round(float(cas_np[i, 0]), 4) for i in sample_indices],
            "pos": [round(float(cas_np[i, 1]), 4) for i in sample_indices],
            "fg": [round(float(1.0 - cas_np[i, 2]), 4) for i in sample_indices],
        }

        top_preds = parsed[:top_k]
        items = []
        gt_clean = []
        if gt_anns:
            for ann in gt_anns:
                start_s, end_s = map(float, ann["segment"])
                gt_entry = {"label": ann["label"], "segment": [start_s, end_s]}
                gt_clean.append(gt_entry)
                items.append(gt_entry)
        for rank, det in enumerate(top_preds, 1):
            items.append({
                "label": det["label"],
                "segment": [float(det["segment"][0]), float(det["segment"][1])],
                "score": float(det["score"]),
                "rank": rank,
            })

        diag_tiou = compute_diag_tiou(gt_clean, top_preds)
        return {
            "video": video_name,
            "device": str(self.device),
            "gpu_name": self.gpu_name,
            "weight_sha256": self.weight_sha256[:12],
            "audio_context": audio_context,
            "scale": scale,
            "class_th": class_th,
            "nms_thresh": nms_thresh,
            "duration_penalty": bool(duration_penalty),
            "forward_ms": round(forward_ms, 2),
            "decode_ms": round(decode_ms, 2),
            "total_ms": round(forward_ms + decode_ms, 2),
            "peak_mb": round(peak_mb, 1),
            "num_segments": num_segments,
            "fps": fps,
            "duration_s": round(duration_s, 2),
            "vid_score": {"n": round(float(score_np[0]), 4), "p": round(float(score_np[1]), 4)},
            "selected_labels": ["n" if int(c) == 0 else "p" for c in pred_ids],
            "proposals": len(parsed),
            "mean_best_tiou": round(diag_tiou, 4) if diag_tiou is not None else None,
            "items": items,
            "curve": curve,
        }

    def infer_video(self, video_name, **kwargs):
        base = self.data_dir / "features" / "test"
        rgb_path = base / "rgb" / f"{video_name}.npy"
        audio_path = base / "logmfcc" / f"{video_name}.npy"
        face_path = base / "img" / f"{video_name}.npy"
        if not (rgb_path.is_file() and audio_path.is_file() and face_path.is_file()):
            raise FileNotFoundError(f"Features for {video_name} not found under {base}")
        fps = float(self.fps_dict.get(video_name, 25.0))
        gt_anns = self.gt_db.get(video_name, {}).get("annotations", [])
        rgb = np.load(rgb_path)
        audio = np.load(audio_path)
        faces = np.load(face_path)
        return self.infer_arrays(rgb, audio, faces, fps, video_name=video_name, gt_anns=gt_anns, **kwargs)


def make_handler(engine, html_path, demo_videos_dir):
    analyze_lock = threading.Lock()
    analyze_state = {"status": "准备就绪"}
    runs_dir = ROOT / "local_runs"
    runs_dir.mkdir(exist_ok=True)
    tools_dir = str(ROOT / "tools")
    if tools_dir not in sys.path:
        sys.path.insert(0, tools_dir)

    def list_demo_videos():
        if not demo_videos_dir.is_dir():
            return []
        return sorted(p.stem for p in demo_videos_dir.iterdir() if p.is_file() and p.suffix.lower() in (".mp4", ".webm", ".mkv"))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[HTTP] {self.address_string()} - {fmt % args}", flush=True)

        def _send_json(self, obj, code=HTTPStatus.OK):
            body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_HEAD(self):
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path.startswith("/demo_videos/"):
                name = Path(urllib.parse.unquote(parsed.path[len("/demo_videos/"):])).name
                target = demo_videos_dir / name
                if target.is_file() and target.suffix.lower() in (".mp4", ".webm", ".mkv"):
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(target.stat().st_size))
                    self.end_headers()
                    return
            self.send_response(HTTPStatus.NOT_FOUND)
            self.end_headers()

        def do_GET(self):
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            if path in ("/", "/VideoSenti.html"):
                data = html_path.read_bytes()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(data)
                return
            if path == "/api/info":
                info = engine.info()
                info["demo_videos"] = list_demo_videos()
                info["mp4_analyze_ready"] = (ROOT / "weights" / "rgb_imagenet.pt").is_file() and (ROOT / "weights" / "ResEmoteNetBS32.pth").is_file()
                self._send_json(info)
                return
            if path == "/status":
                self._send_json({"status": analyze_state["status"]})
                return
            if path.startswith("/demo_videos/"):
                name = Path(urllib.parse.unquote(path[len("/demo_videos/"):])).name
                target = demo_videos_dir / name
                if target.is_file() and target.suffix.lower() in (".mp4", ".webm", ".mkv"):
                    size = target.stat().st_size
                    rng = self.headers.get("Range")
                    if rng and rng.startswith("bytes="):
                        start_s, end_s = rng[6:].split("-", 1)
                        start = int(start_s) if start_s else 0
                        end = int(end_s) if end_s else size - 1
                        end = min(end, size - 1)
                        length = end - start + 1
                        self.send_response(HTTPStatus.PARTIAL_CONTENT)
                        self.send_header("Content-Type", "video/mp4")
                        self.send_header("Accept-Ranges", "bytes")
                        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
                        self.send_header("Content-Length", str(length))
                        self.end_headers()
                        with target.open("rb") as f:
                            f.seek(start)
                            self.wfile.write(f.read(length))
                        return
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Length", str(size))
                    self.end_headers()
                    with target.open("rb") as f:
                        while True:
                            chunk = f.read(1 << 20)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                    return
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def do_POST(self):
            parsed_url = urllib.parse.urlparse(self.path)
            path = parsed_url.path
            qs = urllib.parse.parse_qs(parsed_url.query)
            if path == "/analyze":
                length_s = self.headers.get("Content-Length", "")
                if not length_s.isdigit() or not 0 < int(length_s) <= 1024 ** 3:
                    self._send_json({"error": "请选择不超过 1 GiB 的 MP4"}, HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
                    return
                if not analyze_lock.acquire(False):
                    self._send_json({"error": "另一个视频正在分析中"}, HTTPStatus.CONFLICT)
                    return
                try:
                    folder = Path(tempfile.mkdtemp(prefix=time.strftime("clip_%Y%m%d_%H%M%S_"), dir=runs_dir))
                    started = time.monotonic()
                    def progress(text):
                        analyze_state["status"] = text
                        with (folder / "run.log").open("a", encoding="utf-8") as logf:
                            print(round(time.monotonic() - started, 2), text, file=logf)
                    progress("接收本地 MP4 视频")
                    with tempfile.TemporaryDirectory(dir=folder) as tmp:
                        clip_path = Path(tmp) / "clip.mp4"
                        self.connection.settimeout(90)
                        with clip_path.open("xb") as out:
                            left = int(length_s)
                            while left:
                                chunk = self.rfile.read(min(left, 1024 ** 2))
                                if not chunk:
                                    raise ValueError("视频传输中断")
                                out.write(chunk)
                                left -= len(chunk)
                        progress("正在提取 RGB / 音频 / 人脸三模态特征")
                        import local_features
                        local_features.extract(clip_path, folder, progress)
                    progress(f"使用 {engine.gpu_name} 与 B 组权重定位情感片段")
                    with np.load(folder / "features.npz", allow_pickle=False) as feat:
                        rgb = feat["rgb"]
                        aud = feat["audio"].reshape(-1, 60)
                        face = feat["face"]
                        fps = float(feat["fps"])
                        seconds = float(feat["seconds"])
                        face_hits = int(feat["face_hits"])
                    audio_ctx = qs.get("audio_context", ["continuous"])[0]
                    scale_v = int(qs.get("scale", ["24"])[0])
                    class_th_v = float(qs.get("class_th", ["0.5"])[0])
                    dur_pen = qs.get("duration_penalty", ["0"])[0] in ("1", "true", "True")
                    res = engine.infer_arrays(
                        rgb, aud, face, fps=fps, video_name=folder.name,
                        audio_context=audio_ctx, scale=scale_v, class_th=class_th_v,
                        duration_penalty=dur_pen, top_k=20,
                    )
                    clipped = []
                    for item in res["items"]:
                        a = max(0.0, float(item["segment"][0]))
                        b = min(seconds, float(item["segment"][1]))
                        if b > a:
                            item["segment"] = [a, b]
                            clipped.append(item)
                    for idx, item in enumerate(clipped, 1):
                        item["rank"] = idx
                    res["items"] = clipped
                    res["seconds"] = round(seconds, 2)
                    res["steps"] = int(res["num_segments"])
                    res["face_hits"] = face_hits
                    res["live_upload"] = True
                    (folder / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
                    progress("已完成 · " + folder.name)
                    self._send_json(res)
                except Exception as exc:
                    analyze_state["status"] = "分析失败"
                    traceback.print_exc()
                    self._send_json({"error": str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"}, HTTPStatus.BAD_REQUEST)
                finally:
                    analyze_lock.release()
                return

            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 200 * 1024 * 1024:
                    self._send_json({"error": "Invalid request size"}, HTTPStatus.BAD_REQUEST)
                    return
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                if path == "/api/infer":
                    res = engine.infer_video(
                        payload["video"],
                        audio_context=payload.get("audio_context", "continuous"),
                        scale=payload.get("scale", 24),
                        class_th=payload.get("class_th", 0.5),
                        nms_thresh=payload.get("nms_thresh", 0.5),
                        duration_penalty=payload.get("duration_penalty", False),
                        top_k=payload.get("top_k", 20),
                    )
                    self._send_json(res)
                    return
                if path == "/api/infer_upload":
                    rgb = np.load(io.BytesIO(base64.b64decode(payload["rgb_b64"])), allow_pickle=False)
                    aud = np.load(io.BytesIO(base64.b64decode(payload["logmfcc_b64"])), allow_pickle=False)
                    img = np.load(io.BytesIO(base64.b64decode(payload["img_b64"])), allow_pickle=False)
                    res = engine.infer_arrays(
                        rgb, aud, img,
                        fps=payload.get("fps", 25.0),
                        video_name=payload.get("name", "uploaded_sample"),
                        audio_context=payload.get("audio_context", "continuous"),
                        scale=payload.get("scale", 24),
                        class_th=payload.get("class_th", 0.5),
                        nms_thresh=payload.get("nms_thresh", 0.5),
                        duration_penalty=payload.get("duration_penalty", False),
                        top_k=payload.get("top_k", 20),
                    )
                    self._send_json(res)
                    return
                self._send_json({"error": "Unknown endpoint"}, HTTPStatus.NOT_FOUND)
            except Exception as exc:
                self._send_json({"error": f"{type(exc).__name__}: {exc}"}, HTTPStatus.BAD_REQUEST)

    return Handler


def main():
    p = argparse.ArgumentParser(description="VideoSenti local live PyTorch inference server")
    p.add_argument("--weights", type=Path, default=ROOT / "demo_assets/B/model_seed_123.pkl")
    p.add_argument("--data", type=Path, default=ROOT / "demo_assets/data")
    p.add_argument("--html", type=Path, default=ROOT / "VideoSenti.html")
    p.add_argument("--demo-videos", type=Path, default=ROOT / "demo_videos")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true", help="Open local demo in the browser")
    args = p.parse_args()
    url = f"http://{args.host}:{args.port}/"
    if args.open:
        import webbrowser
        import urllib.request
        try:
            with urllib.request.urlopen(url + "api/info", timeout=2) as response:
                if "available_videos" in json.load(response):
                    webbrowser.open(url)
                    return
        except (OSError, ValueError):
            pass

    class ExclusiveThreadingHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = False

    engine = InferenceEngine(args.weights, args.data, device_name=args.device)
    server = ExclusiveThreadingHTTPServer((args.host, args.port), make_handler(engine, args.html, args.demo_videos))
    print(f"[VideoSenti] Live demo ready at http://{args.host}:{args.port}/", flush=True)
    try:
        if args.open:
            webbrowser.open(url)
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[VideoSenti] Shutting down server.", flush=True)
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
