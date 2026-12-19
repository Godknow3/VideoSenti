"""Unit tests for local live PyTorch inference engine tools/serve_demo.py."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "core"))
sys.path.insert(0, str(ROOT / "tools"))

from model import Model
import serve_demo


class ServeDemoTests(unittest.TestCase):
    def test_align_modalities_and_live_cpu_inference(self):
        rng = np.random.default_rng(7)
        rgb = rng.normal(size=(20, 1024)).astype(np.float32)
        aud = rng.normal(size=(20 * 32 + 5, 60)).astype(np.float32)
        img = rng.normal(size=(22, 256)).astype(np.float32)
        r, a, f, t_steps = serve_demo.align_modalities(rgb, aud, img)
        self.assertEqual(t_steps, 20)
        self.assertEqual(r.shape, (20, 1024))
        self.assertEqual(a.shape, (20, 32, 60))
        self.assertEqual(f.shape, (20, 256))
        np.testing.assert_allclose(a, (aud[: 20 * 32].reshape(20, 32, 60) + 50.0) / 80.0, rtol=1e-6, atol=1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            weights = tmp_p / "model_seed_123.pkl"
            net = Model(1024, 2, 8)
            torch.save(net.state_dict(), weights)

            data_dir = tmp_p / "data"
            for mod, arr in (("rgb", rgb), ("logmfcc", aud), ("img", img)):
                d = data_dir / "features" / "test" / mod
                d.mkdir(parents=True, exist_ok=True)
                np.save(d / "sample_1.npy", arr)
            (data_dir / "fps_dict.json").write_text('{"sample_1": 25.0}', encoding="utf-8")
            (data_dir / "gt.json").write_text(
                '{"database": {"sample_1": {"subset": "test", "annotations": [{"label": "p", "segment": [1.0, 5.0]}]}}}',
                encoding="utf-8",
            )

            engine = serve_demo.InferenceEngine(weights, data_dir, device_name="cpu")
            self.assertIn("sample_1", engine.available_videos)
            res_cont = engine.infer_video("sample_1", audio_context="continuous", scale=4, class_th=0.1, duration_penalty=True)
            self.assertEqual(res_cont["video"], "sample_1")
            self.assertEqual(res_cont["num_segments"], 20)
            self.assertEqual(res_cont["scale"], 4)
            self.assertTrue(len(res_cont["curve"]["times"]) > 0)
            self.assertIn("p", res_cont["vid_score"])
            self.assertIn("n", res_cont["vid_score"])
            self.assertTrue(any(item.get("rank") == 1 for item in res_cont["items"]))

            res_leg = engine.infer_video("sample_1", audio_context="legacy", scale=1, class_th=0.5)
            self.assertEqual(res_leg["audio_context"], "legacy")
            self.assertEqual(res_leg["scale"], 1)


if __name__ == "__main__":
    unittest.main()
