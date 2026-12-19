"""用模拟数据离线验证训练、断点恢复和权重评测。"""
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from main import run


def generate(root):
    rng = np.random.default_rng(11)
    annotations = {}
    (root / "split_train.txt").write_text("train1\ntrain2\n")
    (root / "split_test.txt").write_text("test1\n")
    for video_id in ("train1", "train2", "test1"):
        mode = video_id[:-1]
        annotations[video_id] = {"subset": mode, "annotations": [
            {"label": "p", "segment": [3, 7]}, {"label": "n", "segment": [12, 19]}]}
        for name, shape in [("rgb", (40, 1024)), ("logmfcc", (1280, 60)), ("img", (40, 256))]:
            folder = root / "features" / mode / name
            folder.mkdir(parents=True, exist_ok=True)
            np.save(folder / f"{video_id}.npy", rng.normal(size=shape).astype("float32"))
    (root / "fps_dict.json").write_text(json.dumps({video_id: 25 for video_id in annotations}))
    (root / "gt.json").write_text(json.dumps({"database": annotations}))
    (root / "point_label.csv").write_text("video_id,point,class_index,start_frame,stop_frame\n"
                                          "train2,128,1,75,175\ntrain2,384,0,300,475\n"
                                          "train1,128,1,75,175\ntrain1,384,0,300,475\n")


def smoke(device):
    with TemporaryDirectory() as temp:
        root = Path(temp)
        generate(root)
        folder = root / "run"
        base_args = ["main", "--device", device, "--data_path", temp, "--batch_size", "1",
                  "--eval_interval", "1"]
        with patch.object(sys, "argv", base_args + ["--steps", "1", "--run_dir", str(folder)]):
            run()
        with patch.object(sys, "argv", base_args + ["--steps", "2", "--resume", str(folder / "latest.pt")]):
            run()
        report = json.loads((folder / "training_monitor.json").read_text())
        assert [record["step"] for record in report["history"]] == [1, 2]
        assert report["status"] == "completed"
        with patch.object(sys, "argv", base_args + ["--split", "val", "--model_file", str(folder / "model_seed_123.pkl"),
                                                 "--run_dir", str(root / "eval")]):
            run(evaluate=True)
        assert (folder / "best_result.json").read_bytes() == (root / "eval/temp_result.json").read_bytes()
        with patch.object(sys, "argv", base_args + ["--model_file", str(folder / "model_seed_123.pkl"),
                                                 "--run_dir", str(root / "final")]):
            run(evaluate=True)
        assert list(json.loads((root / "final/temp_result.json").read_text())["results"]) == ["test1"]
        if device == "cuda":
            print("Peak allocated MiB", round(torch.cuda.max_memory_allocated()/2**20))
        print(device, "SMOKE OK")


if __name__ == "__main__":
    smoke(sys.argv[1] if len(sys.argv) > 1 else "cpu")
