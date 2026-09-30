"""Regression tests for policy position encoding migration."""

import unittest

import torch

from physmani_policy.models.utils import position_encodings as policy


class PolicyPositionEncodingsTest(unittest.TestCase):

    def test_cpu_outputs_match_pre_move_baseline(self):
        sinusoidal = policy.SinusoidalPosEmb(8)(
            torch.tensor([1.0, 2.0])
        )
        rotary = policy.RotaryPositionEncoding3D(12)(
            torch.tensor([[[0.1, 0.2, 0.3]]])
        )

        self.assertEqual(tuple(sinusoidal.shape), (2, 8))
        self.assertAlmostEqual(
            sinusoidal[0, 0].item(), 0.8414709568, places=6
        )
        self.assertEqual(tuple(rotary.shape), (1, 1, 12, 2))
        self.assertAlmostEqual(rotary.sum().item(), 13.0608463287, places=5)


if __name__ == "__main__":
    unittest.main()