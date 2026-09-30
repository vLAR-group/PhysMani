"""Regression tests for policy ResNet migration."""

import unittest

import torch

from physmani_policy.models.utils import resnet as policy


class PolicyResNetTest(unittest.TestCase):

    def test_cpu_forward_matches_pre_move_baseline(self):
        previous_threads = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(0)
                model, normalize = policy.load_resnet50(pretrained=False)
                model.eval()
                with torch.no_grad():
                    features = model(torch.randn(1, 3, 64, 64))
        finally:
            torch.set_num_threads(previous_threads)

        self.assertEqual(
            list(features),
            ["res1", "res2", "res3", "res4", "res5"],
        )
        self.assertEqual(
            [tuple(value.shape) for value in features.values()],
            [
                (1, 64, 32, 32),
                (1, 256, 16, 16),
                (1, 512, 8, 8),
                (1, 1024, 4, 4),
                (1, 2048, 2, 2),
            ],
        )
        self.assertAlmostEqual(
            features["res5"].sum().item(), 124375.1875, delta=0.01
        )
        self.assertEqual(normalize.mean, [0.485, 0.456, 0.406])
        self.assertEqual(normalize.std, [0.229, 0.224, 0.225])


if __name__ == "__main__":
    unittest.main()
