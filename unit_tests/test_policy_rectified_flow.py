"""Regression tests for policy flow scheduler migration."""

import unittest

import torch

from physmani_policy.models.utils import rectified_flow as policy


class PolicyRectifiedFlowTest(unittest.TestCase):

    def test_cpu_outputs_match_pre_move_baseline(self):
        scheduler = policy.RFScheduler(noise_sampler="uniform")
        scheduler.set_timesteps(4)

        original = torch.tensor([[1.0, 2.0]])
        noise = torch.tensor([[3.0, 4.0]])
        timestep = torch.tensor([0.25])

        self.assertEqual(
            scheduler.timesteps.tolist(),
            [1.0, 0.75, 0.5, 0.25],
        )
        self.assertEqual(
            scheduler.add_noise(original, noise, timestep).tolist(),
            [[1.5, 2.5]],
        )
        self.assertEqual(
            scheduler.step(
                torch.tensor([[2.0, 4.0]]), 0, original
            ).prev_sample.tolist(),
            [[0.5, 1.0]],
        )
        self.assertEqual(
            scheduler.prepare_target(noise, original).tolist(),
            [[2.0, 2.0]],
        )


if __name__ == "__main__":
    unittest.main()
