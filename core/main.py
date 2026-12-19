"""Train VideoSenti on precomputed video, audio and face features."""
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
        with self.path.with_name("samples.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(dict(step=step, video=video, length=length)), file=f)

    def log_value(self, name, value, step):
        with self.path.open("a", encoding="utf8") as f:
            print(json.dumps(dict(step=step, name=name, value=float(value))), file=f)


def split_ids(root, seed):
    root = Path(root)
    train = read_ids(root / "split_train.txt")
    test_ids = read_ids(root / "split_test.txt")
    if set(train).intersection(test_ids):
        raise ValueError("Training and test video IDs overlap")
    if len(train) < 2:
        raise ValueError("Need at least two training videos for held-out validation")
    test_feat_dirs = [root / "features" / "test" / m for m in ("rgb", "logmfcc", "img")]
    if all(d.is_dir() for d in test_feat_dirs):
        valid_test = [v for v in test_ids if all((d / f"{v}.npy").is_file() for d in test_feat_dirs)]
        skipped = [v for v in test_ids if v not in set(valid_test)]
        if skipped:
            print(f"[Warning] Filtering incomplete test IDs from split: {skipped}", flush=True)
        if not valid_test:
            raise FileNotFoundError(f"Missing test features under {root / 'features' / 'test'}")
        test_ids = valid_test
    eligible = sorted(train)
    gt_file = root / "gt.json"
    if gt_file.is_file():
        db = json.loads(gt_file.read_text(encoding="utf8")).get("database", {})
        annotated = [v for v in eligible if db.get(v, {}).get("annotations")]
        if annotated:
            eligible = annotated
    val_count = min(len(eligible), max(1, round(len(train) * .2)))
    held = set(random.Random(seed).sample(eligible, val_count))
    return {"train": [v for v in train if v not in held],
            "val": [v for v in train if v in held], "test": test_ids}


def dataset(c, split, ids):
    mode = "test" if split == "test" else "train"
    ds = SentiFeature(c.data_path, mode, c.modal, c.feature_fps, -1, "uniform",
                      supervision="point" if split == "train" else "video")
    ds.vid_list = ids
    if split != "train":
        for vid in ids:
            if vid not in ds.anno["database"]:
                raise ValueError(f"Missing evaluation annotations for {vid}")
            fps = float(ds.fps_dict[vid])
            if not np.isfinite(fps) or fps <= 0:
                raise ValueError(f"Invalid FPS for {vid}: {fps}")
    return ds


def stream(ds, c, offset):
    # Recreate only the unused part of the current shuffle on resume.
    epoch, skip = divmod(offset, len(ds))
    while True:
        rng = torch.Generator().manual_seed(c.seed + epoch)
        order = torch.randperm(len(ds), generator=rng).tolist()
        yield from DataLoader(ds, sampler=order[skip:], num_workers=c.num_workers,
                              generator=rng, batch_size=1)
        epoch += 1
        skip = 0


def save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    fd, local_name = tempfile.mkstemp(prefix="videosenti_", suffix=".tmp")
    local_tmp = Path(local_name)
    try:
        import os
        os.close(fd)
        torch.save(obj, local_tmp)
        with local_tmp.open("rb") as src, tmp.open("wb") as dst:
            shutil.copyfileobj(src, dst, length=8 << 20)
        tmp.replace(path)
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    finally:
        local_tmp.unlink(missing_ok=True)


def record_start(folder, net, device, args, splits, start):
    folder.mkdir(parents=True, exist_ok=True)
    run_id = f"{start}_{time.time_ns()}"
    env = dict(python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
               platform=platform.platform(), cuda=torch.version.cuda, device=str(device),
               params=sum(p.numel() for p in net.parameters()),
               trainable=sum(p.numel() for p in net.parameters() if p.requires_grad),
               args=vars(args), split_sizes={k:len(v) for k,v in splits.items()})
    if device.type == "cuda":
        env.update(gpu=torch.cuda.get_device_name(), total_bytes=torch.cuda.get_device_properties(device).total_memory)
    print("Environment", json.dumps(env, default=str), flush=True)
    (folder / f"environment_{run_id}.json").write_text(json.dumps(env, indent=2, default=str),encoding="utf8")
    (folder / "model.txt").write_text(str(net), encoding="utf8")
    root = Path(__file__).resolve().parents[1]
    with zipfile.ZipFile(folder / f"source_{run_id}.zip", "x", zipfile.ZIP_DEFLATED) as archive:
        for dirname in ("core","tests","tools"):
            for p in (root / dirname).rglob("*.py"):
                archive.write(p, p.relative_to(root))
        archive.write(root / "core/requirements.txt", "core/requirements.txt")
    return time.monotonic()


def timing(folder, step, started, device):
    row = dict(step=step, elapsed_s=time.monotonic()-started,
               peak_bytes=torch.cuda.max_memory_allocated() if device.type=="cuda" else 0)
    with (folder / "timing.jsonl").open("a", encoding="utf8") as handle:
        print(json.dumps(row), file=handle)
    print("Resources", row, flush=True)


def run(evaluate=False):
    args = parse_args(evaluate)
    device = resolve_device(args.device)
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    c = Config(args)
    folder = c.output_path
    print("Device", device, "Output", folder, flush=True)
    utils.set_seed(c.seed)
    splits = split_ids(c.data_path, c.split_seed)
    print("Split sizes", {k: len(v) for k, v in splits.items()}, "Evaluating", c.split)
    net = Model(c.len_feature, c.num_classes, c.r_act).to(device)
    net.cls_module.audio_context = c.audio_context
    if args.model_file:
        meta = args.model_file.with_suffix(".json")
        if meta.exists():
            params = json.loads(meta.read_text(encoding="utf8"))
            for name in ("audio_context", "r_act", "split_seed"):
                if params[name] != getattr(c, name):
                    raise ValueError(f"Use --{name} {params[name]} to match the saved model")
        net.load_state_dict(torch.load(args.model_file, map_location="cpu", weights_only=True))
    valid = DataLoader(dataset(c, c.split, splits[c.split]), num_workers=c.num_workers,
                       generator=torch.Generator().manual_seed(c.seed))
    logger = Logger(folder)
    info = defaultdict(list)
    if evaluate:
        started = record_start(folder, net, device, args, splits, 0)
        (folder / "config.txt").write_text(str(c), encoding="utf8")
        (folder / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf8")
        test(net, c, logger, valid, info, 0)
        utils.save_best_record(info, folder / "evaluation.txt")
        timing(folder, 0, started, device)
        return

    train = dataset(c, "train", splits["train"])
    criterion = Total_loss(c.lambdas, bspg_smoothing=c.bspg_smoothing).to(device)
    audio = list(net.cls_module.a_extractor.parameters())
    ids = set(map(id, audio))
    base = [p for p in net.parameters() if id(p) not in ids]
    opt = torch.optim.Adam([{"params": base}, {"params": audio, "lr": 10*c.lr}],
                           lr=c.lr, weight_decay=.0005)
    settings = {k: getattr(c, k) for k in ("seed", "batch_size", "lr", "lambdas",
                "bspg_smoothing", "r_act", "class_thresh", "audio_context", "scale", "split_seed")}
    settings["train_ids"] = list(train.vid_list)
    settings["val_ids"] = list(valid.dataset.vid_list)
    start, best, history = 0, -1., []
    if args.resume:
        # Full training states contain Python and NumPy RNG objects. Use trusted files only.
        state = torch.load(args.resume, map_location="cpu", weights_only=False)
        if settings != state["settings"]:
            raise ValueError("Reuse the checkpoint training parameters and dataset splits")
        start, best, history = state["step"], state["best"], state["history"]
        if start >= c.num_iters:
            raise ValueError(f"Set --steps higher than {start} to continue")
        net.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        criterion.load_state_dict(state["criterion"])
        random.setstate(state["python"])
        np.random.set_state(state["numpy"])
        torch.set_rng_state(state["torch"])
        if device.type == "cuda" and state["cuda"] is not None:
            torch.cuda.set_rng_state(state["cuda"])
        del state
    started = record_start(folder, net, device, args, splits, start)
    (folder / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf8")
    (folder / f"config_{start}.txt").write_text(str(c), encoding="utf8")
    samples = stream(train, c, start*c.batch_size)
    for step in range(start+1, c.num_iters+1):
        before = time.monotonic()
        train_all(net, c, samples, opt, criterion, logger, step)
        logger.log_value("train/seconds", time.monotonic()-before, step)
        if step == start+1 or step % 10 == 0:
            print(f"Step {step}/{c.num_iters}", flush=True)
        if step % args.eval_interval and step != c.num_iters:
            continue
        test(net, c, logger, valid, info, step)
        score = float(info["average_mAP[0.1:0.3]"][-1])
        if not np.isfinite(score):
            raise ValueError("Invalid mAP")
        if score > best:
            best = score
            weights = folder / f"model_seed_{c.seed}.pkl"
            save(net.state_dict(), weights)
            weights.with_suffix(".json").write_text(json.dumps(dict(
                audio_context=c.audio_context, r_act=c.r_act, split_seed=c.split_seed,
                step=step, validation_map=score), indent=2), encoding="utf8")
            shutil.copyfile(folder / "temp_result.json", folder / "best_result.json")
            utils.save_best_record(info, folder / "best_record.txt")
        history.append(dict(step=step, map=score, recall=float(info["Rc@0.20"][-1])))
        reason = collapse_reason(history, c.early_stop_start)
        status = "stopped" if reason else "completed" if step == c.num_iters else "running"
        save_ckpt = (step % args.checkpoint_interval == 0) or (step == c.num_iters) or bool(reason)
        if save_ckpt:
            save(dict(step=step, best=best, history=history, settings=settings,
                      model=net.state_dict(), optimizer=opt.state_dict(), criterion=criterion.state_dict(),
                      python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state(),
                      cuda=torch.cuda.get_rng_state() if device.type == "cuda" else None),
                 folder / "latest.pt")
        monitor = dict(status=status, reason=reason, best_map=best, history=history)
        tmp = folder / "monitor.tmp"
        tmp.write_text(json.dumps(monitor, indent=2), encoding="utf8")
        tmp.replace(folder / "training_monitor.json")
        timing(folder, step, started, device)
        print(status, history[-1], flush=True)
        if reason:
            break


if __name__ == "__main__":
    run()
