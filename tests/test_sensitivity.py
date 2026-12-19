import unittest
from types import SimpleNamespace

import numpy as np
from tools.sensitivity import suppress
from tools.rescore import duration, proposals, proposal_buckets


class SensitivityTests(unittest.TestCase):
    def test_penalty_threshold_and_duration(self):
        rows = [dict(label="p", segment=[10., 30.], score=1.)]
        self.assertEqual(duration(rows, 20), rows)
        self.assertEqual(duration(rows, 30), rows)
        self.assertEqual(duration(rows, 15), duration(rows))
        self.assertAlmostEqual(duration(rows, 10)[0]["score"], 1.-.1*np.log(2.))
        self.assertEqual(rows[0]["score"], 1.)

    def test_recompute_nms_before_suppression(self):
        groups = {0:[[0,1.,0.,3.],[0,.9,1.,4.]],1:[[1,.7,0.,3.]]}
        self.assertEqual(len(suppress(groups,.5)),2)
        self.assertEqual(len(suppress(groups,.6)),3)
        self.assertEqual(len(suppress(groups,.3)),2)

    def test_reference_candidates(self):
        c = SimpleNamespace(scale=1, class_thresh=.5, act_thresh_cas=[.3,.6],
                            act_thresh_agnostic=[.4])
        signal = np.array([[0.,p,.1] for p in [.1,.3,.4,.8,.7,.1]])
        args = (c,np.array([.1,.9]),signal,16.,6)
        self.assertEqual(suppress(proposal_buckets(*args)["baseline"],.5),
                         proposals(*args)["baseline"])
