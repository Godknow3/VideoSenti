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
    parser = argparse.ArgumentParser(description="VideoSenti")
    parser.add_argument("--audio_context", choices=["continuous", "legacy"], default="continuous")
    parser.add_argument("--scale", type=int, default=24)
    parser.add_argument("--split_seed", type=int, default=123)
    if evaluate:
        parser.add_argument("--split", choices=["val", "test"], default="test")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--data_path", "--data-path", default=str(ROOT / "data"))
    parser.add_argument("--run_dir", "--output_path", type=Path)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--eval_interval", type=int, default=20)
    parser.add_argument("--checkpoint_interval", type=int, default=100)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--lambdas", nargs=4, type=float, default=[2, 1, 0.5, 1])
    parser.add_argument("--bspg_smoothing", type=int, choices=[0, 1], default=1)
    parser.add_argument("--early_stop_start", type=int, default=0)
    parser.add_argument("--r_act", type=int, default=8)
    parser.add_argument("--class_th", type=float, default=0.5)
    parser.add_argument("--model_file", type=Path, required=evaluate)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if (
        min(
            args.scale,
            args.steps,
            args.eval_interval,
            args.checkpoint_interval,
            args.batch_size,
            args.r_act,
            args.lr,
        )
        <= 0
    ):
        parser.error(
            "scale, steps, eval_interval, checkpoint_interval, batch_size, r_act and lr must be positive"
        )
    if args.num_workers < 0 or not 0 <= args.seed < 2**32:
        parser.error("Invalid worker count or seed")
    # 续训沿用断点目录和其中的模型参数。
    if args.resume and (args.run_dir or args.model_file):
        parser.error("--resume uses its own run directory and weights")
    if args.resume and not args.resume.is_file():
        parser.error("Checkpoint not found")
    run_dir = args.resume.resolve().parent if args.resume else args.run_dir
    if run_dir is None:
        run_dir = ROOT / "runs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not args.resume and run_dir.exists() and any(run_dir.iterdir()):
        parser.error("Output directory is not empty. Choose a new one or resume.")
    args.output_path = run_dir.resolve()
    return args
