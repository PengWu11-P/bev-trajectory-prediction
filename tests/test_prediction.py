"""Small CPU checks that require no nuScenes files or pretrained weights."""
import sys
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import train_road as model
from train_state_only import StateHead
from eval_summary import baseline_scores
from eval_feedback import oracle_subset, ranked_subset, summarize


class PredictionTests(unittest.TestCase):
    def test_constant_velocity_initialization(self):
        state = torch.tensor([[5., 0., 0.]])
        y, logits = model.Head(1)(torch.zeros(1, 512), state)
        self.assertEqual(y.shape, (1, 1, 12, 2))
        self.assertEqual(y[0, 0, -1].tolist(), [0., 30.])
        self.assertEqual(logits.item(), 0.)

    def test_anchor_initialization(self):
        anchors = torch.randn(5, 12, 2)
        y, scores = model.Head(5, anchors)(torch.zeros(1, 512), torch.zeros(1, 3))
        torch.testing.assert_close(y[0], anchors)
        torch.testing.assert_close(scores, torch.zeros_like(scores))

    def test_ranking_and_midpoint_miss(self):
        pred = [torch.tensor([row]) for row in
                ([0.5, 1.], [1., 1.], [2.1, 3.], [0.8, 0.2], [2., 0.])]
        before, after = model.metrics(pred), model.metrics(pred, 5.)
        self.assertEqual(before['miss'], 1.)
        self.assertEqual(before['minfde'], after['minfde'])
        self.assertEqual(before['offroad_top1'], 1.)
        self.assertEqual(after['offroad_top1'], 0.)

    def test_reranking_applies_to_top_one_even_when_both_survive(self):
        pred = [torch.tensor([row]) for row in
                ([3., 1., 6.], [2., 1., 4.], [3., 1., 6.],
                 [0.8, 0.19, 0.01], [1., 0., 0.])]
        old = summarize(ranked_subset(pred, 0., k=2))
        new = summarize(ranked_subset(pred, 5., k=2))
        self.assertEqual((old['top1'], new['top1']), (3., 1.))
        self.assertEqual(old['minfde'], new['minfde'])
        self.assertEqual(old['mr'], new['mr'])

    def test_minimax_oracle_can_drop_endpoint_winner(self):
        pred = [torch.tensor([row]) for row in
                ([0., 1.], [2., 1.], [4., 1.], [0.6, 0.4], [0., 0.])]
        best = summarize(oracle_subset(pred, k=1))
        self.assertEqual(best['mr'], summarize(pred)['mr'])
        self.assertGreater(best['minfde'], summarize(pred)['minfde'])

    def test_missing_best_state_preserves_existing_file(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'best.pt'
            path.write_bytes(b'previous')
            with self.assertRaises(RuntimeError):
                model.save_best(model.Head(1), None, path)
            self.assertEqual(path.read_bytes(), b'previous')

    def test_state_only_ignores_image_features(self):
        net = StateHead(5)
        torch.nn.init.normal_(net.net[-1].weight)
        state = torch.randn(2, 3)
        a = net(torch.zeros(2, 512), state)
        b = net(torch.ones(2, 512), state)
        torch.testing.assert_close(a, b)

    def test_baselines_use_separate_winners_and_strict_threshold(self):
        truth = torch.zeros(1, 12, 2)
        paths = torch.zeros(1, 2, 12, 2)
        paths[0, 0, :-1, 1] = 3
        paths[0, 1, -1, 1] = 2
        scores = baseline_scores(paths, truth)
        self.assertAlmostEqual(scores['minade'], 2 / 12)
        self.assertEqual(scores['minfde'], 0.)
        self.assertEqual(scores['miss'], 0.)

    def test_road_weight_penalizes_nonwinning_modes(self):
        paths = torch.zeros(1, 2, 12, 2)
        paths[:, 1, :, 0] = 1.
        field = torch.zeros(1, 250, 250)
        field[:, :, 128:] = 1.5
        args = (paths, torch.zeros(1, 2), torch.zeros(1, 12, 2), field)
        base, _ = model.total_loss(*args)
        weighted, penalty = model.total_loss(*args, road_weight=5)
        self.assertAlmostEqual(penalty.item(), 0.5)
        self.assertAlmostEqual((weighted - base).item(), 2.5)

    def test_distance_lookup(self):
        y = torch.zeros(1, 1, 12, 2)
        y[0, 0, -1, 1] = 60.
        d = model.sample_distance(y, torch.ones(1, 250, 250), 'nearest')
        self.assertEqual(d[0, 0, 0].item(), 1.)
        self.assertEqual(d[0, 0, -1].item(), 0.)


if __name__ == '__main__':
    unittest.main()
