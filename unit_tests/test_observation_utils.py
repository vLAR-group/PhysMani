"""Tests for the migrated observation helpers."""

import contextlib
import io
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

import physmani_bench.env as benchmark_env


class FakeCameraSensor:

    def __init__(self, name, rgb, depth):
        self._name = name
        self._rgb = rgb
        self._depth = depth
        self.handle_count = 0
        self.extrinsics = np.eye(4, dtype=np.float32)
        self.intrinsics = np.eye(3, dtype=np.float32)

    def get_name(self):
        return self._name

    def handle_explicitly(self):
        self.handle_count += 1

    def capture_rgb(self):
        return self._rgb.copy()

    def capture_depth(self):
        return self._depth.copy()

    def get_matrix(self):
        return self.extrinsics

    def get_intrinsic_matrix(self):
        return self.intrinsics

    def get_near_clipping_plane(self):
        return 0.1

    def get_far_clipping_plane(self):
        return 1.1


class FakeMaskSensor:

    def __init__(self, mask):
        self._mask = mask
        self.handle_count = 0

    def handle_explicitly(self):
        self.handle_count += 1

    def capture_rgb(self):
        return self._mask.copy()


class ObservationUtilityTest(unittest.TestCase):

    def test_observation_helper_move_preserves_contracts(self):
        objects = torch.tensor(
            [
                [1, 2, 3],
                [4, 5, 6],
                [1, 2, 3],
            ]
        )
        indices = [[1, 2, 3]]

        mask_2d = benchmark_env.get_mask_with_obj_indices_ts(
            objects,
            indices,
        )
        torch.testing.assert_close(
            mask_2d,
            torch.tensor([True, False, True]),
        )

        batched_objects = torch.stack(
            [
                objects,
                torch.flip(objects, dims=[0]),
            ]
        )
        mask_3d = benchmark_env.get_mask_with_obj_indices_ts(
            batched_objects,
            indices,
        )
        torch.testing.assert_close(
            mask_3d,
            torch.tensor(
                [
                    [True, False, True],
                    [True, False, True],
                ]
            ),
        )

        with self.assertRaises(ValueError):
            benchmark_env.get_mask_with_obj_indices_ts(
                torch.zeros(3),
                indices,
            )

        rgb = np.array(
            [
                [[0.0, 0.5, 1.0], [1.0, 0.5, 0.0]],
                [[0.25, 0.5, 0.75], [0.75, 0.5, 0.25]],
            ],
            dtype=np.float32,
        )
        depth = np.array(
            [
                [0.0, 0.25],
                [0.5, 1.0],
            ],
            dtype=np.float32,
        )
        mask = np.ones((2, 2, 3), dtype=np.float32)

        camera = FakeCameraSensor("8", rgb, depth)
        mask_camera = FakeMaskSensor(mask)
        observation = SimpleNamespace()
        expected_point_cloud = np.full(
            (2, 2, 3),
            7.0,
            dtype=np.float32,
        )
        pointcloud_generator = mock.Mock(
            return_value=expected_point_cloud
        )

        with mock.patch.object(
            benchmark_env,
            "pointcloud_from_depth_and_camera_params_inplace",
            pointcloud_generator,
        ):
            with contextlib.redirect_stdout(io.StringIO()):
                benchmark_env.update_obs(
                    observation,
                    ["8"],
                    [camera],
                    [mask_camera],
                )

        self.assertEqual(camera.handle_count, 1)
        self.assertEqual(mask_camera.handle_count, 1)
        np.testing.assert_array_equal(
            observation.cam8_rgb,
            rgb * 255,
        )
        np.testing.assert_array_equal(
            observation.cam8_depth,
            depth,
        )
        np.testing.assert_array_equal(
            observation.cam8_mask,
            mask,
        )
        np.testing.assert_array_equal(
            observation.cam8_point_cloud,
            expected_point_cloud,
        )

        pointcloud_generator.assert_called_once()
        depth_m, extrinsics, intrinsics = (
            pointcloud_generator.call_args.args
        )
        np.testing.assert_allclose(
            depth_m,
            0.1 + depth * (1.1 - 0.1),
        )
        np.testing.assert_array_equal(
            extrinsics,
            camera.extrinsics,
        )
        np.testing.assert_array_equal(
            intrinsics,
            camera.intrinsics,
        )


if __name__ == "__main__":
    unittest.main()