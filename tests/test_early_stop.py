import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
from early_stop import collapse_reason


class EarlyStopTests(unittest.TestCase):
    def rows(self, values, end=400):
        return [dict(step=end - 20 * (len(values) - i - 1), map=v, recall=.6)
                for i, v in enumerate(values)]

    def test_sustained_decline_stops_at_halfway(self):
        self.assertEqual(collapse_reason(self.rows([.20, .15, .15, .15])),
                         'sustained_map_collapse')
        self.assertIsNone(collapse_reason(self.rows([.20, .15, .15, .15], 380)))

    def test_plateau_recovery_and_small_noise_continue(self):
        for values in ([.20, .20, .20, .20], [.20, .15, .15, .20], [.20, .19, .19, .19]):
            self.assertIsNone(collapse_reason(self.rows(values)))

    def test_recall_collapse_and_disabled_guard(self):
        rows = self.rows([.20] * 4)
        for row in rows[1:]:
            row['recall'] = .4
        self.assertEqual(collapse_reason(rows), 'sustained_recall_collapse')
        self.assertIsNone(collapse_reason(rows, start_step=0))

    def test_nonfinite_stops_immediately(self):
        self.assertEqual(collapse_reason(self.rows([float('nan')], 20)), 'nonfinite_map')
