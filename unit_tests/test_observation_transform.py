"""Tests for shared observation projection and tensor layout."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np
import torch

from physmani_bench import env


class ObservationTransformTest(unittest.TestCase):


    def test_projection_uses_camera_pose_and_intrinsics(self):
        extrinsics = np.eye(4)
        extrinsics[:3, 3] = [1.0, 2.0, 0.0]
        intrinsics = np.array([
            [100.0, 0.0, 32.0],
            [0.0, 200.0, 24.0],
            [0.0, 0.0, 1.0],
        ])
        obs = SimpleNamespace(
            gripper_pose=np.array([1.5, 2.25, 2.0, 0, 0, 0, 1]),
            misc={
                "front_camera_extrinsics": extrinsics,
                "front_camera_intrinsics": intrinsics,
            },
        )
        sensor = Mock()
        sensor.get_matrix.return_value = extrinsics
        sensor.get_intrinsic_matrix.return_value = intrinsics

        self.assertEqual(env.obs_to_attn(obs, "front"), (57, 49))
        self.assertEqual(env.obs_to_attn_from_sensor(obs, sensor), (57, 49))
        sensor.get_matrix.assert_called_once_with()
        sensor.get_intrinsic_matrix.assert_called_once_with()

    def test_transform_preserves_normalization_and_channel_order(self):
        shape = (2, 3, 3)
        rgb0 = np.zeros(shape)
        rgb0[0, 0] = [0.0, 127.5, 255.0]
        rgb1 = np.full(shape, 255.0)
        original = rgb0.copy()
        observations = {
            "rgb": [rgb0, rgb1],
            "depth": [np.full(shape, 2.0), np.full(shape, 3.0)],
            "pc": [np.full(shape, 4.0), np.full(shape, 5.0)],
            "mask": [np.full(shape, 6.0), np.full(shape, 7.0)],
        }

        result = env.transform(observations)
        self.assertEqual(tuple(result.shape), (24, 2, 3))
        self.assertEqual(result.dtype, torch.float32)
        expected_channels = torch.tensor(
            [-1.0] * 3 + [1.0] * 3 + [2.0] * 3 + [3.0] * 3
            + [4.0] * 3 + [5.0] * 3 + [6.0] * 3 + [7.0] * 3
        )
        self.assertTrue(torch.equal(result[:, 1, 2], expected_channels))
        self.assertTrue(
            torch.equal(result[:3, 0, 0], torch.tensor([-1.0, 0.0, 1.0]))
        )
        np.testing.assert_array_equal(rgb0, original)

        rgb_only = {"rgb": [rgb0, rgb1], "pc": [], "mask": []}
        self.assertTrue(torch.equal(env.transform(rgb_only), result[:6]))
        with self.assertRaises(NotImplementedError):
            env.transform(observations, augmentation=True)


if __name__ == "__main__":
    unittest.main()