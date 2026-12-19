import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
from options import resolve_device
from eval.eval_detection import compute_average_precision_detection
from utils import upgrade_resolution


class DeviceTests(unittest.TestCase):
    @patch('torch.cuda.is_available', return_value=False)
    def test_no_gpu(self, _):
        self.assertEqual(resolve_device("auto").type, "cpu")
        with self.assertRaises(RuntimeError):
            resolve_device("cuda")

    def test_single_frame(self):
        x = np.array([[[.8]]])
        np.testing.assert_allclose(upgrade_resolution(x, 24), np.full((24, 1, 1), .8))

    def test_no_predictions(self):
        ap, precision, recall = compute_average_precision_detection(
            pd.DataFrame(), pd.DataFrame(), np.linspace(.1, .3, 5))
        np.testing.assert_array_equal([ap, precision, recall], np.zeros((3, 5)))
