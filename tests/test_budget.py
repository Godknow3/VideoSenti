import unittest
from tools.budget import estimate


class BudgetTests(unittest.TestCase):
    def test_counts_partial_interval_and_all_evaluations(self):
        out = estimate(21, 2, 1, [1, 2, 3], 16, 2**30, 40, 100)
        self.assertAlmostEqual(out['hours_per_run'] * 3600, 524)
        self.assertAlmostEqual(out['total_units'], (524 * 3 + 105) * 1.25 / 1800)
        self.assertFalse(out['fits'])
        self.assertEqual(out['pilot_peak_gib'], 1)

    def test_fail_closed(self):
        for i, value in enumerate([0, 0, float('inf'), [1], 2, 0, 0, 0]):
            args = [20, 2, 10, [1, 1, 1], 5, 1, 40, 99]
            args[i] = value
            with self.assertRaises(ValueError):
                estimate(*args)

