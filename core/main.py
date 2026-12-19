"""使用预提取的画面、音频和人脸特征训练或评测 VideoSenti。"""

from collections import defaultdict
import json
import random
import time
import platform
import sys
import zipfile
import shutil
import tempfile

import numpy as np
import torch
from torch.utils.data import DataLoader

from config import Config
from early_stop import collapse_reason
from model import Model
from options import parse_args, resolve_device
from pathlib import Path
from senti_features import SentiFeature, read_ids
from test_all import test
from train import train_all, Total_loss
import utils


class Logger:
    def __init__(self, folder):
        self.path = folder / "metrics.jsonl"

    def sample(self, step, video, length):
        with self.path.with_name("samples.jsonl").open("a", encoding="utf8") as sample_log:
            print(json.dumps(dict(step=step, video=video, length=length)), file=sample_log)

    def log_value(self, name, value, step):
        with self.path.open("a", encoding="utf8") as metrics_log:
            print(json.dumps(dict(step=step, name=name, value=float(value))), file=metrics_log)


def split_ids(root, seed):
    root = Path(root)
    train_ids = read_ids(root / "split_train.txt")
    test_ids = read_ids(root / "split_test.txt")
    if set(train_ids).intersection(test_ids):
        raise ValueError("Training and test video IDs overlap")
    if len(train_ids) < 2:
        raise ValueError("Need at least two training videos for held-out validation")
    test_feature_dirs = [root / "features" / "test" / modality for modality in ("rgb", "logmfcc", "img")]
    if all(feature_dir.is_dir() for feature_dir in test_feature_dirs):
        complete_test_ids = [
            video_id
            for video_id in test_ids
            if all((feature_dir / f"{video_id}.npy").is_file() for feature_dir in test_feature_dirs)
        ]
        skipped_ids = [video_id for video_id in test_ids if video_id not in set(complete_test_ids)]
        if skipped_ids:
            print(f"[Warning] Filtering incomplete test IDs from split: {skipped_ids}", flush=True)
        if not complete_test_ids:
            raise FileNotFoundError(f"Missing test features under {root / 'features' / 'test'}")
        test_ids = complete_test_ids
    # 仅从原训练集留出验证视频，若有片段标注则优先选择带标注的视频。
    validation_pool = sorted(train_ids)
    gt_file = root / "gt.json"
    if gt_file.is_file():
        database = json.loads(gt_file.read_text(encoding="utf8")).get("database", {})
        annotated_ids = [
            video_id for video_id in validation_pool if database.get(video_id, {}).get("annotations")
        ]
        if annotated_ids:
            validation_pool = annotated_ids
    val_count = min(len(validation_pool), max(1, round(len(train_ids) * 0.2)))
    validation_ids = set(random.Random(seed).sample(validation_pool, val_count))
    return {
        "train": [video_id for video_id in train_ids if video_id not in validation_ids],
        "val": [video_id for video_id in train_ids if video_id in validation_ids],
        "test": test_ids,
    }


def dataset(c, split, ids):
    mode = "test" if split == "test" else "train"
    features = SentiFeature(
        c.data_path,
        mode,
        c.modal,
        c.feature_fps,
        -1,
        "uniform",
        supervision="point" if split == "train" else "video",
    )
    features.vid_list = ids
    if split != "train":
        for video_id in ids:
            if video_id not in features.anno["database"]:
                raise ValueError(f"Missing evaluation annotations for {video_id}")
            fps = float(features.fps_dict[video_id])
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"Invalid FPS for {video_id}: {fps}")
    return features


def stream(ds, c, offset):
    # 续训时用轮次和种子重建本轮顺序，跳过已参与训练的视频。
    epoch, consumed_samples = divmod(offset, len(ds))
    while True:
        generator = torch.Generator().manual_seed(c.seed + epoch)
        sample_order = torch.randperm(len(ds), generator=generator).tolist()
        yield from DataLoader(
            ds,
            sampler=sample_order[consumed_samples:],
            num_workers=c.num_workers,
            generator=generator,
            batch_size=1,
        )
        epoch += 1
        consumed_samples = 0


def save(obj, path):
    path = Path(path)
    pending_file = path.with_suffix(path.suffix + ".tmp")
    file_descriptor, local_name = tempfile.mkstemp(prefix="videosenti_", suffix=".tmp")
    local_file = Path(local_name)
    try:
        import os

        os.close(file_descriptor)
        # 先在本地写完，再复制到目标目录的临时文件，最后替换正式文件。
        torch.save(obj, local_file)
        with local_file.open("rb") as source, pending_file.open("wb") as destination:
            shutil.copyfileobj(source, destination, length=8 << 20)
        pending_file.replace(path)
    except BaseException:
        pending_file.unlink(missing_ok=True)
        raise
    finally:
        local_file.unlink(missing_ok=True)


def record_start(folder, net, device, args, splits, start):
    folder.mkdir(parents=True, exist_ok=True)
    run_id = f"{start}_{time.time_ns()}"
    environment = dict(
        python=sys.version,
        torch=str(torch.__version__),
        numpy=np.__version__,
        platform=platform.platform(),
        cuda=torch.version.cuda,
        device=str(device),
        params=sum(parameter.numel() for parameter in net.parameters()),
        trainable=sum(parameter.numel() for parameter in net.parameters() if parameter.requires_grad),
        args=vars(args),
        split_sizes={split_name: len(video_ids) for split_name, video_ids in splits.items()},
    )
    if device.type == "cuda":
        environment.update(
            gpu=torch.cuda.get_device_name(),
            total_bytes=torch.cuda.get_device_properties(device).total_memory,
        )
    print("Environment", json.dumps(environment, default=str), flush=True)
    (folder / f"environment_{run_id}.json").write_text(
        json.dumps(environment, indent=2, default=str), encoding="utf8"
    )
    (folder / "model.txt").write_text(str(net), encoding="utf8")
    root = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(folder / f"source_{run_id}.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for dirname in ("core", "tests", "tools"):
            for source_path in (root / dirname).rglob("*.py"):
                archive.write(source_path, source_path.relative_to(root))
        archive.write(root / "core/requirements.txt", "core/requirements.txt")
    return time.monotonic()


def timing(folder, step, started, device):
    row = dict(
        step=step,
        elapsed_s=time.monotonic() - started,
        peak_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else 0,
    )
    with (folder / "timing.jsonl").open("a", encoding="utf8") as handle:
        print(json.dumps(row), file=handle)
    print("Resources", row, flush=True)


def run(evaluate=False):
    args = parse_args(evaluate)
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    config = Config(args)
    run_dir = config.output_path
    print("Device", device, "Output", run_dir, flush=True)
    utils.set_seed(config.seed)
    splits = split_ids(config.data_path, config.split_seed)
    print(
        "Split sizes",
        {split_name: len(video_ids) for split_name, video_ids in splits.items()},
        "Evaluating",
        config.split,
    )
    net = Model(config.len_feature, config.num_classes, config.r_act).to(device)
    net.cls_module.audio_context = config.audio_context
    if args.model_file:
        metadata_path = args.model_file.with_suffix(".json")
        if metadata_path.exists():
            saved_config = json.loads(metadata_path.read_text(encoding="utf8"))
            for name in ("audio_context", "r_act", "split_seed"):
                if saved_config[name] != getattr(config, name):
                    raise ValueError(f"Use --{name} {saved_config[name]} to match the saved model")
        net.load_state_dict(torch.load(args.model_file, map_location="cpu", weights_only=True))
    eval_loader = DataLoader(
        dataset(config, config.split, splits[config.split]),
        num_workers=config.num_workers,
        generator=torch.Generator().manual_seed(config.seed),
    )
    logger = Logger(run_dir)
    eval_metrics = defaultdict(list)
    if evaluate:
        started = record_start(run_dir, net, device, args, splits, 0)
        (run_dir / "config.txt").write_text(str(config), encoding="utf8")
        (run_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf8")
        test(net, config, logger, eval_loader, eval_metrics, 0)
        utils.save_best_record(eval_metrics, run_dir / "evaluation.txt")
        timing(run_dir, 0, started, device)
        return

    train_dataset = dataset(config, "train", splits["train"])
    criterion = Total_loss(config.lambdas, bspg_smoothing=config.bspg_smoothing).to(device)
    # 音频提取器单独分组，学习率设为基础学习率的 10 倍。
    audio_parameters = list(net.cls_module.a_extractor.parameters())
    audio_parameter_ids = set(map(id, audio_parameters))
    base_parameters = [
        parameter for parameter in net.parameters() if id(parameter) not in audio_parameter_ids
    ]
    optimizer = torch.optim.Adam(
        [{"params": base_parameters}, {"params": audio_parameters, "lr": 10 * config.lr}],
        lr=config.lr,
        weight_decay=0.0005,
    )
    settings = {
        setting_name: getattr(config, setting_name)
        for setting_name in (
            "seed",
            "batch_size",
            "lr",
            "lambdas",
            "bspg_smoothing",
            "r_act",
            "class_thresh",
            "audio_context",
            "scale",
            "split_seed",
        )
    }
    settings["train_ids"] = list(train_dataset.vid_list)
    settings["val_ids"] = list(eval_loader.dataset.vid_list)
    start_step, best_map, history = 0, -1.0, []
    if args.resume:
        # 完整断点含 Python 和 NumPy 的随机数状态，只加载可信文件。
        checkpoint = torch.load(args.resume, map_location="cpu", weights_only=False)
        if settings != checkpoint["settings"]:
            raise ValueError("Reuse the checkpoint training parameters and dataset splits")
        start_step, best_map, history = checkpoint["step"], checkpoint["best"], checkpoint["history"]
        if start_step >= config.num_iters:
            raise ValueError(f"Set --steps higher than {start_step} to continue")
        net.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        criterion.load_state_dict(checkpoint["criterion"])
        random.setstate(checkpoint["python"])
        np.random.set_state(checkpoint["numpy"])
        torch.set_rng_state(checkpoint["torch"])
        if device.type == "cuda" and checkpoint["cuda"] is not None:
            torch.cuda.set_rng_state(checkpoint["cuda"])
        del checkpoint
    started = record_start(run_dir, net, device, args, splits, start_step)
    (run_dir / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf8")
    (run_dir / f"config_{start_step}.txt").write_text(str(config), encoding="utf8")
    train_samples = stream(train_dataset, config, start_step * config.batch_size)
    for step in range(start_step + 1, config.num_iters + 1):
        step_started = time.monotonic()
        train_all(net, config, train_samples, optimizer, criterion, logger, step)
        logger.log_value("train/seconds", time.monotonic() - step_started, step)
        if step == start_step + 1 or step % 10 == 0:
            print(f"Step {step}/{config.num_iters}", flush=True)
        # 按评测间隔检查验证集，最后一步也要评测。
        if step % args.eval_interval and step != config.num_iters:
            continue
        test(net, config, logger, eval_loader, eval_metrics, step)
        validation_map = float(eval_metrics["average_mAP[0.1:0.3]"][-1])
        if not np.isfinite(validation_map):
            raise ValueError("Invalid mAP")
        if validation_map > best_map:
            best_map = validation_map
            weights_path = run_dir / f"model_seed_{config.seed}.pkl"
            save(net.state_dict(), weights_path)
            weights_path.with_suffix(".json").write_text(
                json.dumps(
                    dict(
                        audio_context=config.audio_context,
                        r_act=config.r_act,
                        split_seed=config.split_seed,
                        step=step,
                        validation_map=validation_map,
                    ),
                    indent=2,
                ),
                encoding="utf8",
            )
            shutil.copyfile(run_dir / "temp_result.json", run_dir / "best_result.json")
            utils.save_best_record(eval_metrics, run_dir / "best_record.txt")
        history.append(dict(step=step, map=validation_map, recall=float(eval_metrics["Rc@0.20"][-1])))
        stop_reason = collapse_reason(history, config.early_stop_start)
        status = "stopped" if stop_reason else "completed" if step == config.num_iters else "running"
        save_checkpoint = (
            (step % args.checkpoint_interval == 0) or (step == config.num_iters) or bool(stop_reason)
        )
        if save_checkpoint:
            save(
                dict(
                    step=step,
                    best=best_map,
                    history=history,
                    settings=settings,
                    model=net.state_dict(),
                    optimizer=optimizer.state_dict(),
                    criterion=criterion.state_dict(),
                    python=random.getstate(),
                    numpy=np.random.get_state(),
                    torch=torch.get_rng_state(),
                    cuda=torch.cuda.get_rng_state() if device.type == "cuda" else None,
                ),
                run_dir / "latest.pt",
            )
        monitor = dict(status=status, reason=stop_reason, best_map=best_map, history=history)
        pending_monitor = run_dir / "monitor.tmp"
        pending_monitor.write_text(json.dumps(monitor, indent=2), encoding="utf8")
        pending_monitor.replace(run_dir / "training_monitor.json")
        timing(run_dir, step, started, device)
        print(status, history[-1], flush=True)
        if stop_reason:
            break


if __name__ == "__main__":
    run()
