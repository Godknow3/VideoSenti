import unittest
from types import SimpleNamespace
import numpy as np
from tools.rescore import contrast, duration, proposals


class RescoreTests(unittest.TestCase):
    def test_duration_only_changes_long_scores(self):
        rows = [dict(segment=[0, s], score=1., label="p") for s in (2, 15, 30, 60)]
        out = duration(rows)
        self.assertEqual(out[:2], rows[:2])
        self.assertAlmostEqual(out[2]["score"], 1 - .1*np.log(2))
        self.assertLess(out[3]["score"], out[2]["score"])
        self.assertEqual(rows[3]["score"], 1.)

    def test_edges(self):
        y = np.array([0., 0., 1., 1., 0., 0.])
        self.assertEqual(contrast(y, 2, 4, 1), 1.)
        self.assertEqual(contrast(y, 0, 6, 1), 0.)
        self.assertEqual(contrast(y, 0, 2, 1), -1.)
        self.assertEqual(contrast(y, 2, 3, 1), .5)

    def test_scores_have_independent_effects(self):
        c = SimpleNamespace(class_thresh=.5, scale=1, act_thresh_cas=[.5], act_thresh_agnostic=[])
        y = np.array([[0.,a,0.] for a in (.1,.2,.8,.8,.2,.1)])
        result = proposals(c, np.array([.1,.9]), y,16.,len(y))
        for rows in result.values():
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["label"], "p")
            self.assertEqual(rows[0]["segment"], [2.,4.])
        base = result["baseline"][0]["score"]
        self.assertAlmostEqual(result["raw"][0]["score"], base-.2)
        self.assertAlmostEqual(result["boundary"][0]["score"], base+.3)
        self.assertEqual(result["duration"], result["baseline"])

