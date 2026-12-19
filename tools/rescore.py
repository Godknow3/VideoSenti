"""固定模型权重，仅在验证集上比较三种候选片段评分方法与基线。"""
import argparse
import csv
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT))
import utils
from main import dataset, Model, DataLoader
from config import Config
from eval.eval_detection import ANETdetection
from tools.experiment import weight_id

MODES = ("baseline", "duration", "raw", "boundary")


def duration(rows, threshold=15.):
    # 在非极大值抑制后调整分数，便于用已保存的预测复现排序。
    return [dict(x, score=x["score"] - 0.1 * math.log(max(1., (x["segment"][1]-x["segment"][0])/threshold)))
            for x in rows]


def contrast(y, start, end, width):
    """在原始类别响应上计算区间 [start, end) 两端的内外均值差，保留正负号。"""
    window = min(width, end - start)
    contrasts = []
    if start > 0:
        contrasts.append(y[start:start+window].mean() - y[max(start-window, 0):start].mean())
    if end < len(y):
        contrasts.append(y[end-window:end].mean() - y[end:end+window].mean())
    return float(np.mean(contrasts)) if contrasts else 0.


def proposal_buckets(c, score, signal, fps, n):
    pred = np.flatnonzero(score >= c.class_thresh)
    if not len(pred):
        pred = np.array([score.argmax()])
    cas = utils.upgrade_resolution(signal[:, pred, None], c.scale)
    fg = utils.upgrade_resolution((1-signal[:, -1])[:, None, None], c.scale)
    seconds_per_step = 16 * n / (fps * len(signal) * c.scale)
    buckets = {key: defaultdict(list) for key in ("baseline", "raw", "boundary")}
    for by_class, levels in [(True, c.act_thresh_cas), (False, c.act_thresh_agnostic)]:
        for level in levels:
            masked = np.where(cas < level, 0., cas) if by_class else cas
            index = [np.where(masked[:, j, 0] > 0) if by_class else
                     np.where((fg[:, 0, 0] >= level) & (fg[:, 0, 0] > 0))
                     for j in range(len(pred))]
            args = (score, pred, c.scale, n, fps, len(signal))
            baseline = utils.get_proposal_oic(index, masked, *args)
            raw = utils.get_proposal_oic(index, cas, *args) if by_class else baseline
            for baseline_group, raw_group in zip(baseline, raw):
                class_id = baseline_group[0][0]
                buckets["baseline"][class_id].extend(baseline_group)
                buckets["raw"][class_id].extend(raw_group)
                class_response = cas[:, list(pred).index(class_id), 0]
                for _, value, start_s, end_s in baseline_group:
                    delta = contrast(
                        class_response, round(start_s / seconds_per_step),
                        round(end_s / seconds_per_step), c.scale
                    )
                    buckets["boundary"][class_id].append(
                        [class_id, value + 0.5 * delta, start_s, end_s]
                    )
    return buckets


def proposals(c, score, signal, fps, n):
    buckets = proposal_buckets(c, score, signal, fps, n)
    output = {k: utils.result2json([p for items in groups.values()
                                    for p in utils.nms(items, thresh=0.5)])
              for k, groups in buckets.items()}
    output["duration"] = duration(output["baseline"])
    return output


def read(path):
    return json.loads(path.read_text(encoding="utf8"))


def write(path, obj):
    path.write_text(json.dumps(obj, allow_nan=False), encoding="utf8")


def evaluate(path, predictions, data, ids):
    if set(predictions) != set(ids):
        raise ValueError("Incomplete validation predictions")
    write(path, dict(version="VERSION 1.3", results=predictions, external_data={"used": True}))
    ev = ANETdetection(str(data/"gt.json"), str(path), subset="val", video_ids=ids,
                       tiou_thresholds=np.linspace(.1, .3, 5), verbose=False, check_status=False)
    scores, _, _ = ev.evaluate()
    return [float(scores.mean()), *scores.tolist()]


def run(data, root, group, out, replay=False):
    started = time.monotonic()
    src = root/group
    manifest = read(src/"verified.json")
    weights = src/"model_seed_123.pkl"
    for f in ["splits.json", "best_result.json", "model_seed_123.json"] + ([] if replay else [weights.name]):
        if weight_id(src/f) != manifest[f]["sha256"]:
            raise ValueError("Hash mismatch: "+f)
    ids = read(src/"splits.json")["val"]
    if ids != read(root/"A/splits.json")["val"]:
        raise ValueError("Different validation videos")
    meta = read(weights.with_suffix(".json"))
    out.mkdir(parents=True, exist_ok=False)
    write(out/"protocol.json", dict(group=group, validation_ids=ids, meta=meta,
          weights=manifest[weights.name], device="cpu", torch=torch.__version__, replay=replay))
    archived = read(src/"best_result.json")["results"]
    if replay:
        result = {"baseline": archived, "duration": {v: duration(rows) for v, rows in archived.items()}}
    else:
        c = Config(SimpleNamespace(lr=1e-5, steps=800, data_path=str(data), output_path=out,
            batch_size=1, num_workers=0, lambdas=[2,1,.5,1], bspg_smoothing=group!="C",
            early_stop_start=0, r_act=meta["r_act"], class_th=.5, scale=24,
            audio_context=meta["audio_context"], split_seed=meta["split_seed"], split="val",
            model_file=weights, seed=123))
        utils.set_seed(c.seed)
        net = Model(c.len_feature, c.num_classes, c.r_act)
        net.cls_module.audio_context = c.audio_context
        net.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        net.eval()
        result = {k:{} for k in MODES}
        fps = read(data/"fps_dict.json")
        loader = DataLoader(dataset(c, "val", ids), batch_size=1, num_workers=0)
        with torch.no_grad():
            for i, (_, features, _, _, _, names, lengths, _) in enumerate(loader):
                name = names[0]
                score, signal, _, _ = net(features)
                score, signal = score[0].numpy(), signal[0].numpy()
                if not np.isfinite(score).all() or not np.isfinite(signal).all():
                    raise ValueError(name)
                np.savez_compressed(out/f"cas_{i:03d}.npz", video=name, score=score,
                                    signal=signal, fps=fps[name], n=int(lengths[0]))
                for k, rows in proposals(c, score, signal, fps[name], int(lengths[0])).items():
                    result[k][name] = rows
                if (i+1)%5==0 or i==0:
                    print(group, i+1, "/", len(ids), name, round(time.monotonic()-started,1), flush=True)
    scores = {k:evaluate(out/(k+".json"), pred, data, ids) for k,pred in result.items()}
    reference = float(meta["validation_map"])
    drift = abs(scores["baseline"][0]-reference)
    write(out/"scores.json",dict(scores=scores, historical=reference, drift=drift,
                                  seconds=time.monotonic()-started))
    print(group, scores, "baseline drift", drift, flush=True)
    if drift > (1e-6 if replay else .001):
        raise ValueError("Baseline changed by over tolerance. Inspect saved scores before comparing.")
    return scores


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output/"comparison.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group","method","mean_mAP","mAP10","mAP15","mAP20","mAP25","mAP30"])
        for group in "ABC":
            rows = run(args.data,args.root,group,args.output/group,args.replay)
            writer.writerows([[group,k,*scores] for k,scores in rows.items()])
            f.flush()
    print("Finished",args.output,flush=True)
