import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'core'))
from senti_features import SentiFeature
from model import CPC
from transformer import FaceCentricInteraction
from train import GeneralizedCE, PSSCLoss
from train import PaperFocal as Focal
import utils


class RuntimeTests(unittest.TestCase):
    def test_bspg_merge_preserves_distant_seeds_and_annotations(self):
        point = torch.zeros(1, 40, 2)
        point[0, 15] = torch.tensor([.9, .1])
        seeds = torch.zeros(1, 40, 3)
        seeds[0, 15, :2] = point[0, 15]
        seeds[0, 35] = torch.tensor([.8, .1, .1])
        background = torch.ones(1, 40)
        scores = torch.full_like(seeds, .2)
        scores[0, 16, -1] = .96
        merged, background_mask = utils.merge_bspg_foreground(seeds, background, point, scores)
        torch.testing.assert_close(merged[0, 35], seeds[0, 35])
        torch.testing.assert_close(merged[0, 15], seeds[0, 15])
        torch.testing.assert_close(merged[0, 16], seeds[0, 16])
        self.assertAlmostEqual(merged[0, 8, 0].item(), .6, places=6)
        self.assertEqual(background_mask[0, 8].item(), 0)
        self.assertEqual(background_mask[0, 16].item(), 1)
        self.assertEqual(merged[0, 0].sum().item(), 0)

    def test_bspg_switch_changes_actual_focal_gradient(self):
        from train import Focal as LegacyFocal
        point = torch.zeros(1, 40, 2)
        point[0, 20] = torch.tensor([.9, .1])
        scores = torch.full((1, 40, 3), .2)
        scores[..., -1] = .8  # 提高背景分数，阻止原有逻辑向两侧扩展前景。
        gradients = []
        for enabled in (False, True):
            prediction = scores.clone().requires_grad_()
            LegacyFocal([2, 1, .5, 1], bspg_smoothing=enabled)(prediction, point)[0].backward()
            self.assertTrue(torch.isfinite(prediction.grad).all())
            gradients.append(prediction.grad.clone())
        self.assertLess(gradients[1][0, 19, 0].item(), 0)
        self.assertFalse(torch.allclose(gradients[0], gradients[1]))

    def test_fci_returns_paper_fmix_and_backpropagates(self):
        module = FaceCentricInteraction(dim=8, headnum=2, dropout=0)
        audio = torch.randn(2, 5, 8, requires_grad=True)
        visual = torch.randn(2, 5, 8, requires_grad=True)
        face = torch.randn(2, 5, 8, requires_grad=True)

        f_mix = module(audio, visual, face)
        self.assertEqual(f_mix.shape, (2, 5, 16))
        f_mix.sum().backward()
        for feature in (audio, visual, face):
            self.assertTrue(torch.isfinite(feature.grad).all())

    def test_bspg_matches_paper_smoothing_and_background_threshold(self):
        point_labels = torch.zeros(1, 17, 2)
        point_labels[0, 8] = torch.tensor([0.1, 0.9])
        scores = torch.zeros(1, 17, 3)

        pseudo = utils.BSPG(point_labels, scores)

        self.assertAlmostEqual(pseudo[0, 8, 1].item(), 1.0, places=6)
        self.assertAlmostEqual(pseudo[0, 1, 1].item(), 0.6, places=6)
        self.assertAlmostEqual(pseudo[0, 15, 1].item(), 0.6, places=6)
        self.assertAlmostEqual(pseudo[0, 8, 2].item(), 0.0, places=6)
        self.assertAlmostEqual(pseudo[0, 0, 2].item(), 0.0, places=6)

        scores[0, 8, 2] = 0.95
        pseudo = utils.BSPG(point_labels, scores)
        self.assertEqual(pseudo[0, 8, 1].item(), 0.0)
        self.assertEqual(pseudo[0, 8, 2].item(), 1.0)

    def test_focal_alignment_backpropagates_through_both_predictions(self):
        criterion = Focal([1, 0.05])
        pseudo = torch.rand(1, 8, 3)
        local = torch.rand(1, 8, 3, requires_grad=True)
        global_prediction = torch.rand(1, 8, 3, requires_grad=True)

        loss = criterion(local, pseudo) + criterion(global_prediction, pseudo)
        loss.backward()

        self.assertIsNotNone(local.grad)
        self.assertIsNotNone(global_prediction.grad)
        self.assertTrue(torch.isfinite(local.grad).all())
        self.assertTrue(torch.isfinite(global_prediction.grad).all())

    def test_restored_total_loss_has_finite_backward(self):
        from train import Total_loss
        torch.manual_seed(123)
        logits = torch.randn(1, 40, 3, requires_grad=True)
        raw = logits.sigmoid()
        cas = torch.cat([raw[..., :2] * (1 - raw[..., 2:]), raw[..., 2:]], -1)
        features = torch.randn(1, 40, 8, requires_grad=True)
        sent_logits = torch.randn(1, 40, 1, requires_grad=True)
        distribution = torch.randn(1, 2, requires_grad=True)
        cpc = torch.tensor(1.0, requires_grad=True)
        point = torch.zeros(1, 40, 2)
        point[0, 8] = torch.tensor([.9, .1])
        point[0, 28] = torch.tensor([.1, .9])
        criterion = Total_loss([2, 1, .5, 1])
        total, parts = criterion(None, cas, None, distribution.softmax(-1),
            features, sent_logits.sigmoid(), None, torch.tensor([[.5, .5]]),
            torch.ones(1, 2), point, cpc, 1)
        total.backward()
        for tensor in (logits, features, sent_logits, distribution, cpc):
            self.assertIsNotNone(tensor.grad)
            self.assertTrue(torch.isfinite(tensor.grad).all())
        self.assertTrue(torch.isfinite(total))
        self.assertIn('loss_recover_cpc', parts)

    def dataset(self, root, mode='train', point=16, dims=(1024, 60, 256)):
        root = Path(root)
        (root / ('split_' + mode + '.txt')).write_text('sample\n')
        (root / 'fps_dict.json').write_text(json.dumps({'sample': 30}))
        (root / 'gt.json').write_text(json.dumps({'database': {'sample': {
            'annotations': [{'label': 'p', 'segment': [0, 1]}]}}}))
        if mode == 'train':
            with (root / 'point_label.csv').open('w', newline='') as f:
                writer = csv.writer(f)
                writer.writerow(['video_id', 'point', 'class_index', 'start_frame', 'stop_frame'])
                writer.writerow(['sample', point, 1, 0, 999999])
        for modal, length, dim in zip(('rgb', 'logmfcc', 'img'), (3, 96, 3), dims):
            folder = root / 'features' / mode / modal
            folder.mkdir(parents=True)
            np.save(folder / 'sample.npy', np.ones((length, dim), dtype=np.float32))
        return SentiFeature(str(root), mode, 'all', 25, -1, 'uniform')

    def test_only_point_supplies_supervision(self):
        with tempfile.TemporaryDirectory() as root:
            item = self.dataset(root)[0]
            self.assertEqual(item[3].shape, (3, 2))
            self.assertEqual(torch.nonzero(item[3].sum(-1)).flatten().tolist(), [1])
            self.assertEqual(item[7].tolist(), [0, 1])

    def test_eval_does_not_require_training_csv(self):
        with tempfile.TemporaryDirectory() as root:
            item = self.dataset(root, mode='test')[0]
            self.assertEqual(item[3].sum().item(), 0)
            self.assertTrue(np.isfinite(item[7]).all())

    def test_outside_point_is_rejected_not_clamped(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, 'outside'):
                self.dataset(root, point=80)[0]

    def test_incompatible_features_are_rejected(self):
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaisesRegex(ValueError, 'unsupported feature dimensions'):
                self.dataset(root, dims=(1024, 768, 1024))[0]

    def test_gce_batch_equals_individual_losses(self):
        torch.manual_seed(3)
        score = torch.rand(2, 9, 1, requires_grad=True)
        cas = torch.rand(2, 9, 3)
        point = torch.zeros(2, 9, 2)
        loss = GeneralizedCE()
        together = loss(score, cas, point)
        separate = sum(loss(score[i:i+1], cas[i:i+1], point[i:i+1]) for i in range(2)) / 2
        torch.testing.assert_close(together, separate)
        together.backward()
        self.assertTrue(torch.isfinite(score.grad).all())

    def test_zero_cpc_inputs_have_finite_gradients(self):
        module = CPC(4, 4, num_layer=1)
        x = torch.zeros(2, 3, 4, requires_grad=True)
        y = torch.zeros(2, 4, 3, requires_grad=True)
        loss = module(x, y)
        self.assertGreaterEqual(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertTrue(torch.isfinite(y.grad).all())

    def test_pssc_uses_gsp_weighted_topk_and_excludes_annotations(self):
        features = torch.tensor([[[1., 0.], [0., 1.], [.9, .1], [.8, .2], [.1, .9], [.2, .8], [.7, .3], [.3, .7]]])
        point = torch.zeros(1, 8, 2)
        point[0, 0, 0] = 1
        point[0, 1, 1] = 1
        weight = torch.ones(1, 8, 1)
        weight[0, 2] = 0
        mined = PSSCLoss(topk_divisor=8).mine_positive_sets(weight, features, point)

        self.assertEqual(mined[0][0]['indices'].tolist(), [3])
        self.assertEqual(mined[0][1]['indices'].tolist(), [4])
        self.assertNotIn(0, mined[0][0]['indices'].tolist())
        self.assertNotIn(1, mined[0][1]['indices'].tolist())

    def test_pssc_treats_point_label_point_one_as_soft_not_annotated(self):
        features = torch.tensor([[[1., 0.], [0., 1.], [.9, .1], [.1, .9], [.8, .2], [.2, .8], [.7, .3], [.3, .7]]])
        point = torch.zeros(1, 8, 2)
        point[0, 0] = torch.tensor([.9, .1])
        point[0, 1] = torch.tensor([.1, .9])
        mined = PSSCLoss().mine_positive_sets(torch.ones(1, 8, 1), features, point)

        torch.testing.assert_close(mined[0][0]['prototype'], features[0, 0])
        torch.testing.assert_close(mined[0][1]['prototype'], features[0, 1])
        for class_set in mined[0].values():
            self.assertNotIn(0, class_set['indices'].tolist())
            self.assertNotIn(1, class_set['indices'].tolist())

    def test_short_batched_pssc_loss(self):
        x = torch.randn(2, 8, 8, requires_grad=True)
        point = torch.zeros(2, 8, 2)
        point[:, 0, 0] = .9
        point[:, 2, 1] = .9
        loss = PSSCLoss()(torch.rand(2, 8, 1), x, point)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_pssc_pushes_other_class_set_away_from_anchor(self):
        point = torch.zeros(1, 8, 2)
        point[0, 0, 0] = 1
        point[0, 1, 1] = 1
        weight = torch.ones(1, 8, 1)
        separated = torch.tensor([[[1., 0.], [0., 1.], [1., 0.], [.9, .1], [0., 1.], [.1, .9], [.8, .2], [.2, .8]]])
        confused = separated.clone()
        confused[0, 4] = torch.tensor([1., 0.])
        confused[0, 5] = torch.tensor([.9, .1])
        confused[0, 7] = torch.tensor([.8, .2])

        criterion = PSSCLoss(topk_divisor=8)
        separated_loss = criterion(weight, separated, point)
        confused_loss = criterion(weight, confused, point)
        self.assertLess(separated_loss.item(), confused_loss.item())
        self.assertNotAlmostEqual(separated_loss.item(), torch.log(torch.tensor(2.)).item())

    def test_pssc_without_two_annotated_classes_is_safe(self):
        x = torch.randn(1, 8, 4, requires_grad=True)
        point = torch.zeros(1, 8, 2)
        point[0, 0, 0] = 1
        loss = PSSCLoss()(torch.ones(1, 8, 1), x, point)
        loss.backward()
        self.assertEqual(loss.item(), 0)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_empty_point_seed_is_safe(self):
        seed, background = utils.select_seed_act_score(torch.rand(2, 4, 3), torch.zeros(2, 4, 3))
        self.assertEqual(seed.sum().item(), 0)
        self.assertEqual(background.sum().item(), 0)


if __name__ == '__main__':
    unittest.main()
