"""Lock metric behavior before moving the WM helpers."""

import math
import unittest

import torch

from physmani_wm.metric_utils import compute_l2error_ts, compute_psnr_ts


class WorldModelMetricTest(unittest.TestCase):
    def test_psnr_reduces_each_image_and_returns_float32(self):
        estimate = torch.zeros((3, 3, 2, 2), dtype=torch.float64)
        target = torch.zeros_like(estimate)
        estimate[1].fill_(0.5)
        estimate[2, 0, 0, 0] = 1.0
        original_estimate = estimate.clone()
        original_target = target.clone()

        result = compute_psnr_ts(estimate, target)

        # The third image has one squared error across twelve values.
        expected = torch.tensor([
            100.0,
            10.0 * math.log10(4.0),
            10.0 * math.log10(12.0),
        ], dtype=torch.float32)

        self.assertEqual(tuple(result.shape), (3,))
        self.assertEqual(result.dtype, torch.float32)
        torch.testing.assert_close(result, expected)
        self.assertTrue(torch.equal(estimate, original_estimate))
        self.assertTrue(torch.equal(target, original_target))

    def test_psnr_preserves_the_existing_error_floor(self):
        estimate = torch.zeros((2, 3, 2, 2), dtype=torch.float32)
        target = torch.zeros_like(estimate)
        estimate[1].fill_(1e-6)

        result = compute_psnr_ts(estimate, target)

        # Both errors fall below the existing MSE floor.
        torch.testing.assert_close(
            result,
            torch.tensor([100.0, 100.0]),
        )
        self.assertTrue(torch.isfinite(result).all().item())

    def test_depth_l2_preserves_batch_reduction_and_dtype(self):
        estimate = torch.tensor([
            [[[0.0, 0.0], [0.0, 0.0]]],
            [[[3.0, 4.0], [0.0, 0.0]]],
            [[[-6.0, 0.0], [0.0, 8.0]]],
        ], dtype=torch.float64)
        target = torch.zeros_like(estimate)
        original_estimate = estimate.clone()
        original_target = target.clone()

        result = compute_l2error_ts(estimate, target)

        self.assertEqual(tuple(result.shape), (3,))
        self.assertEqual(result.dtype, torch.float64)
        torch.testing.assert_close(
            result,
            torch.tensor([0.0, 5.0, 10.0], dtype=torch.float64),
        )
        self.assertTrue(torch.equal(estimate, original_estimate))
        self.assertTrue(torch.equal(target, original_target))


if __name__ == "__main__":
    unittest.main(verbosity=2)