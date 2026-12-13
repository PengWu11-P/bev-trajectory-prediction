"""Small CPU checks that require no nuScenes files or pretrained weights."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import train_road as model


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

    def test_distance_lookup(self):
        y = torch.zeros(1, 1, 12, 2)
        y[0, 0, -1, 1] = 60.
        d = model.sample_distance(y, torch.ones(1, 250, 250), 'nearest')
        self.assertEqual(d[0, 0, 0].item(), 1.)
        self.assertEqual(d[0, 0, -1].item(), 0.)


if __name__ == '__main__':
    unittest.main()
