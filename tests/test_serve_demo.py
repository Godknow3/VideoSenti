"""验证本地 PyTorch 推理服务的三模态对齐和视频预测。"""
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
        audio = rng.normal(size=(20 * 32 + 5, 60)).astype(np.float32)
        face = rng.normal(size=(22, 256)).astype(np.float32)
        aligned_rgb, aligned_audio, aligned_face, time_steps = serve_demo.align_modalities(rgb, audio, face)
        self.assertEqual(time_steps, 20)
        self.assertEqual(aligned_rgb.shape, (20, 1024))
        self.assertEqual(aligned_audio.shape, (20, 32, 60))
        self.assertEqual(aligned_face.shape, (20, 256))
        np.testing.assert_allclose(aligned_audio, (audio[: 20 * 32].reshape(20, 32, 60) + 50.0) / 80.0, rtol=1e-6, atol=1e-6)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights = root / "model_seed_123.pkl"
            net = Model(1024, 2, 8)
            torch.save(net.state_dict(), weights)

            data_dir = root / "data"
            for modality, features in (("rgb", rgb), ("logmfcc", audio), ("img", face)):
                folder = data_dir / "features" / "test" / modality
                folder.mkdir(parents=True, exist_ok=True)
                np.save(folder / "sample_1.npy", features)
            (data_dir / "fps_dict.json").write_text('{"sample_1": 25.0}', encoding="utf-8")
            (data_dir / "gt.json").write_text(
                '{"database": {"sample_1": {"subset": "test", "annotations": [{"label": "p", "segment": [1.0, 5.0]}]}}}',
                encoding="utf-8",
            )

            engine = serve_demo.InferenceEngine(weights, data_dir, device_name="cpu")
            self.assertIn("sample_1", engine.available_videos)
            continuous_result = engine.infer_video("sample_1", audio_context="continuous", scale=4, class_th=0.1, duration_penalty=True)
            self.assertEqual(continuous_result["video"], "sample_1")
            self.assertEqual(continuous_result["num_segments"], 20)
            self.assertEqual(continuous_result["scale"], 4)
            self.assertTrue(len(continuous_result["curve"]["times"]) > 0)
            self.assertIn("p", continuous_result["vid_score"])
            self.assertIn("n", continuous_result["vid_score"])
            self.assertTrue(any(item.get("rank") == 1 for item in continuous_result["items"]))

            legacy_result = engine.infer_video("sample_1", audio_context="legacy", scale=1, class_th=0.5)
            self.assertEqual(legacy_result["audio_context"], "legacy")
            self.assertEqual(legacy_result["scale"], 1)


if __name__ == "__main__":
    unittest.main()
