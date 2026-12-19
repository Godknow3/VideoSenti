import unittest
import numpy as np
from tools.combine import combo


class ComboTests(unittest.TestCase):
    def test_boundary_then_duration(self):
        x = np.zeros((60, 3), dtype=np.float32)
        x[:, 2] = .18
        x[3:7, 0] = .7
        x[14:50, 0] = .9
        variants = combo(np.array([.9,.1]), x, 16., len(x))
        a, b = variants["boundary"], variants["combined"]
        self.assertEqual(len(a),len(b))
        lengths = [v["segment"][1]-v["segment"][0] for v in a]
        self.assertLess(min(lengths),15)
        self.assertGreater(max(lengths),15)
        for old,new,d in zip(a,b,lengths):
            self.assertEqual(old["segment"],new["segment"])
            self.assertEqual(old["label"],new["label"])
            self.assertAlmostEqual(old["score"]-new["score"],.1*np.log(max(1,d/15)))

    def test_short_sequences_keep_boundary_scores(self):
        x = np.array([[.1,.5,.2],[.2,.8,.1],[.3,.1,.5]])
        variants = combo(np.array([.8,.9]),x,25.,len(x))
        self.assertTrue(variants["boundary"])
        self.assertEqual(variants["combined"],variants["boundary"])
