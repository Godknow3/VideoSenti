import argparse
from datetime import datetime
from pathlib import Path
import torch

ROOT = Path(__file__).resolve().parents[1]


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Use --device cpu or --device auto.")
    return torch.device(name)


def parse_args(evaluate=False):
    p = argparse.ArgumentParser(description="VideoSenti")
    p.add_argument("--audio_context", choices=["continuous", "legacy"], default="continuous")
    p.add_argument("--scale", type=int, default=24)
    p.add_argument("--split_seed", type=int, default=123)
    if evaluate:
        p.add_argument("--split", choices=["val", "test"], default="test")
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--data_path", "--data-path", default=str(ROOT / "data"))
    p.add_argument("--run_dir", "--output_path", type=Path)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--seed", type=int, default=123)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--eval_interval", type=int, default=20)
    p.add_argument("--checkpoint_interval", type=int, default=100)
    p.add_argument("--batch_size", type=int, default=8)
    p.add_argument("--lambdas", nargs=4, type=float, default=[2, 1, .5, 1])
    p.add_argument("--bspg_smoothing", type=int, choices=[0, 1], default=1)
    p.add_argument("--early_stop_start", type=int, default=0)
    p.add_argument("--r_act", type=int, default=8)
    p.add_argument("--class_th", type=float, default=.5)
    p.add_argument("--model_file", type=Path, required=evaluate)
    p.add_argument("--resume", type=Path)
    args = p.parse_args()
    if min(args.scale, args.steps, args.eval_interval, args.checkpoint_interval, args.batch_size, args.r_act, args.lr) <= 0:
        p.error("scale, steps, eval_interval, checkpoint_interval, batch_size, r_act and lr must be positive")
    if args.num_workers < 0 or not 0 <= args.seed < 2**32:
        p.error("Invalid worker count or seed")
    if args.resume and (args.run_dir or args.model_file):
        p.error("--resume uses its own run directory and weights")
    if args.resume and not args.resume.is_file():
        p.error("Checkpoint not found")
    folder = args.resume.resolve().parent if args.resume else args.run_dir
    if folder is None:
        folder = ROOT / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not args.resume and folder.exists() and any(folder.iterdir()):
        p.error("Output directory is not empty. Choose a new one or resume.")
    args.output_path = folder.resolve()
    return args
