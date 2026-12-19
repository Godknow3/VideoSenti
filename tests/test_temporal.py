import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "core"))
from main import split_ids
from model import audio_windows
import pandas as pd
from eval.eval_detection import ANETdetection, compute_average_precision_detection
from utils import get_proposal_oic, nms


class TemporalTests(unittest.TestCase):
    def test_chunk_neighbours(self):
        x = torch.arange(601)[None, :]
        left, _, right = audio_windows(x, 0, 600, "continuous")
        self.assertEqual((left[0, 0].item(), right[0, -1].item()), (0, 600))
        left, _, right = audio_windows(x, 600, 601, "continuous")
        self.assertEqual((left.item(), right.item()), (599, 600))
        self.assertEqual(audio_windows(x, 0, 600, "legacy")[0][0, 0].item(), 599)

    def test_one_step(self):
        x = torch.ones(1, 1, 32, 60)
        for window in audio_windows(x, 0, 1, "continuous"):
            torch.testing.assert_close(window, x)

    def test_continuous_nms(self):
        proposals = [[0, .9, 0, .2], [0, .8, .2, .4], [0, .7, .01, .19]]
        self.assertEqual(nms(proposals, .5), proposals[:2])

    def test_first_index_is_a_region(self):
        segments = [np.where(np.array([1, 0]) > 0)]
        result = get_proposal_oic(segments, np.ones((2, 1, 1)), [.8], [0], 2, 1, 25, 1)
        self.assertEqual(result[0][0][2:], [0., .32])

    def test_ap_sorted_duplicate_and_unknown_video(self):
        gt = pd.DataFrame({"video-id":[1,2],"t-start":[0.,0.],"t-end":[1.,1.]},index=[7,8])
        pred = pd.DataFrame({"video-id":[2,1,1,3],"t-start":[0.]*4,
                             "t-end":[.25,1.,1.,1.],"score":[.1,.7,.8,.9]})
        ap, _, _ = compute_average_precision_detection(gt, pred, [.1,.3])
        np.testing.assert_allclose(ap,[.5,.25])

    def test_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            train = root / "split_train.txt"
            train.write_text("a\nb\nc\nd\ne\n")
            (root / "split_test.txt").write_text("f\n")
            ids = split_ids(root, 123)
            self.assertEqual(len(ids["val"]), 1)
            self.assertFalse(set(ids["train"]) & set(ids["val"]))
            train.write_text("e\nd\nc\nb\na\n")
            self.assertEqual(ids["val"], split_ids(root, 123)["val"])
            train.write_text("a\nf\n")
            with self.assertRaises(ValueError):
                split_ids(root, 123)

    def test_only_selected_videos_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            gt, pred = Path(tmp)/"gt.json", Path(tmp)/"pred.json"
            ann = {"label": "p", "segment": [0, 1]}
            gt.write_text(json.dumps({"database": {v: {"subset": "train", "annotations": [ann]}
                                                  for v in ("a", "b")}}))
            pred.write_text(json.dumps({"results": {"a": [dict(ann, score=.8)]},
                                        "version": "1", "external_data": {}}))
            metric = ANETdetection(gt, pred, video_ids=["a"])
            self.assertAlmostEqual(metric.evaluate()[1], 1.)
