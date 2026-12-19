import io
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import zipfile
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"core"))
from tools.extract_data import extract
from transformer import TransformerEncoder


class CloudTests(unittest.TestCase):
    def test_matched_archive_lengths(self):
        from tools.dataset import SPECS, NAMES
        # ZIP64 EOCD position in part_02 plus 56-byte record, locator and EOCD.
        self.assertEqual(sum(n for n,_ in SPECS), 0x5b9572a2a+56+20+22)
        self.assertNotEqual(NAMES[0], "VideoSenti.zip.part_00")

    def test_split_zip(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("VideoSenti/split_train.txt", "abc")
                z.writestr("VideoSenti/features/train/img/abc.npy", "data")
                z.writestr("VideoSenti/video/extra", "ignore")
            data = buf.getvalue()
            paths = [root/str(i) for i in range(3)]
            for p, b in zip(paths, [data[:25],data[25:-13],data[-13:]]):
                p.write_bytes(b)
            out = extract(paths, root/"out")
            self.assertEqual((out/"features/train/img/abc.npy").read_text(), "data")
            self.assertFalse((out/"video").exists())
            extract(paths, out)
            (out/"split_train.txt").write_text("xyz")
            with self.assertRaises(ValueError):
                extract(paths, out)

    def test_long_sequence_backward(self):
        module = TransformerEncoder(8, 2, 1)
        x = torch.randn(512, 1, 8, requires_grad=True)
        module(x, x, x)[0,0,0].backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad.abs().sum().item(), 0)

    def test_stage_skips_completed_runs(self):
        from unittest.mock import patch
        from tools import experiment
        with TemporaryDirectory() as root:
            root = Path(root)
            train_dir = root / "A"
            train_dir.mkdir()
            for name in ("model_seed_123.pkl","model_seed_123.json","latest.pt","best_record.txt",
                         "best_result.json","samples.jsonl","splits.json","model.txt",
                         "metrics.jsonl","timing.jsonl","evaluation.jsonl"):
                (train_dir / name).write_text("ok", encoding="utf8")
            (train_dir / "training_monitor.json").write_text(
                '{"status":"completed","history":[{"step":10}]}', encoding="utf8")
            eval_dir = root / "B_s1"
            eval_dir.mkdir()
            for name in ("config.txt","evaluation.txt","temp_result.json","splits.json",
                         "model.txt","metrics.jsonl","timing.jsonl","evaluation.jsonl"):
                (eval_dir / name).write_text("ok", encoding="utf8")
            (root/"B").mkdir()
            weight = root/"B"/"model_seed_123.pkl"
            weight.write_bytes(b"model")
            (eval_dir/"weight.sha256").write_text(experiment.weight_id(weight))
            experiment.verify(eval_dir, False)
            with patch.object(experiment, "run_logged") as mocked:
                experiment.stage(root, root, "A", "cpu", steps=10)
                experiment.stage(root, root, "B_s1", "cpu")
                weight.write_bytes(b"other")
                with self.assertRaisesRegex(ValueError, "checkpoint"):
                    experiment.stage(root, root, "B_s1", "cpu")
                (train_dir/"metrics.jsonl").write_text("changed")
                with self.assertRaisesRegex(ValueError, "changed"):
                    experiment.stage(root, root, "A", "cpu", steps=10)
                mocked.assert_not_called()
            self.assertTrue((train_dir / "verified.json").is_file())

    def test_feature_only_zip_and_split_filtering(self):
        import json
        from main import split_ids
        from tools.report import examples
        with TemporaryDirectory() as root:
            root = Path(root)
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
                z.writestr("VideoSenti/features/train/rgb/v1.npy", "r")
                z.writestr("VideoSenti/features/train/logmfcc/v1.npy", "a")
                z.writestr("VideoSenti/features/train/img/v1.npy", "f")
                z.writestr("VideoSenti/features/train/openface/v1.npy", "skip")
                for m in ("rgb", "logmfcc", "img"):
                    z.writestr(f"VideoSenti/features/test/{m}/t_ok.npy", "ok")
            zp = root / "part0"
            zp.write_bytes(buf.getvalue())
            out = extract([zp], root / "data")
            self.assertTrue((out / "features/train/rgb/v1.npy").is_file())
            self.assertFalse((out / "features/train/openface").exists())
            (out / "split_train.txt").write_text("v1\nv2\nv_unann\n", encoding="utf8")
            (out / "split_test.txt").write_text("t_ok\nt_missing\n", encoding="utf8")
            gt = {"database": {
                "v1": {"subset": "train", "annotations": [{"label": "p", "segment": ["1.5", "4.5"]}]},
                "v2": {"subset": "train", "annotations": [{"label": "n", "segment": ["2.0", "5.0"]}]},
                "v_unann": {"subset": "train", "annotations": []},
                "t_ok": {"subset": "test", "annotations": [{"label": "p", "segment": ["0.5", "2.5"]}]},
            }}
            (out / "gt.json").write_text(json.dumps(gt), encoding="utf8")
            ids = split_ids(out, 123)
            self.assertEqual(ids["test"], ["t_ok"])
            self.assertNotIn("v_unann", ids["val"])
            self.assertIn("v_unann", ids["train"])
            diag = examples(gt["database"], {"t_ok": [{"label": "p", "score": 0.9, "segment": [0.5, 2.5]}]})
            self.assertAlmostEqual(diag[0]["mean_best_tiou"], 1.0)

    def test_macos_32bit_wrapped_large_zip_repair(self):
        import struct
        from tools.extract_data import _repair_wrapped_offsets

        # Build a small valid ZIP, then shift its central directory + EOCD past 2 * 2^32
        # with 32-bit wrapped EOCD offset_cd, reproducing macOS ditto >4 GiB archives.
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            z.writestr("VideoSenti/features/train/rgb/a.npy", b"hello_chunk0")
            z.writestr("VideoSenti/features/train/img/a.npy", b"world_chunk1")
        raw_zip = buf.getvalue()
        eocd_pos = raw_zip.rfind(b"PK\x05\x06")
        eocd = bytearray(raw_zip[eocd_pos:])
        cd_size, cd_off = struct.unpack("<II", eocd[12:20])
        local_blob = raw_zip[:cd_off]
        cd_blob = raw_zip[cd_off:eocd_pos]

        shift = 2 << 32  # 8 GiB virtual offset for Central Directory
        virtual_cd_off = shift + cd_off
        eocd[16:20] = struct.pack("<I", virtual_cd_off & 0xFFFFFFFF)
        virtual_total = virtual_cd_off + len(cd_blob) + len(eocd)

        class SparseStream(io.RawIOBase):
            def __init__(self):
                self.pos = 0
            def readable(self): return True
            def seekable(self): return True
            def tell(self): return self.pos
            def seek(self, off, whence=0):
                base = (0, self.pos, virtual_total)[whence]
                self.pos = base + off
                return self.pos
            def readinto(self, b):
                if self.pos >= virtual_total:
                    return 0
                n = min(len(b), virtual_total - self.pos)
                out = bytearray(n)
                for i in range(n):
                    p = self.pos + i
                    if p < len(local_blob):
                        out[i] = local_blob[p]
                    elif virtual_cd_off <= p < virtual_cd_off + len(cd_blob):
                        out[i] = cd_blob[p - virtual_cd_off]
                    elif p >= virtual_cd_off + len(cd_blob):
                        out[i] = eocd[p - (virtual_cd_off + len(cd_blob))]
                b[:n] = out
                self.pos += n
                return n

        with io.BufferedReader(SparseStream()) as stream, zipfile.ZipFile(stream) as zf:
            with self.assertRaises(zipfile.BadZipFile):
                zf.read("VideoSenti/features/train/rgb/a.npy")
        with io.BufferedReader(SparseStream()) as stream, zipfile.ZipFile(stream) as zf:
            _repair_wrapped_offsets(zf, stream, virtual_total)
            self.assertEqual(zf.read("VideoSenti/features/train/rgb/a.npy"), b"hello_chunk0")
            self.assertEqual(zf.read("VideoSenti/features/train/img/a.npy"), b"world_chunk1")

    def test_checkpoint_interval_option_and_buffered_save(self):
        import sys
        import tempfile
        from unittest import mock
        core_dir = str(Path(__file__).resolve().parents[1] / "core")
        if core_dir not in sys.path:
            sys.path.insert(0, core_dir)
        import options
        import main as train_main
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            with mock.patch.object(sys, "argv", ["main.py", "--run_dir", str(out), "--checkpoint_interval", "100"]):
                args = options.parse_args(False)
            self.assertEqual(args.checkpoint_interval, 100)
            self.assertEqual(args.eval_interval, 20)
            target = Path(tmp) / "ckpt.pt"
            train_main.save({"step": 100, "ok": True}, target)
            self.assertTrue(target.is_file())
            self.assertFalse(target.with_suffix(".pt.tmp").exists())
            loaded = train_main.torch.load(target, map_location="cpu", weights_only=False)
            self.assertEqual(loaded, {"step": 100, "ok": True})





