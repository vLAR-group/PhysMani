"""Tests for the migrated camera and geometry helpers."""

import math
import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

import physmani_bench.env as benchmark_env


class CameraUtilityTest(unittest.TestCase):

    def test_camera_helper_move_preserves_contracts(self):
        self.assertAlmostEqual(
            benchmark_env.focal2fov(1.0, 2.0),
            math.pi / 2,
        )

        normalized = benchmark_env.normalize_rgb(
            np.array([-1.0, 0.0, 1.0], dtype=np.float32)
        )
        np.testing.assert_allclose(
            normalized,
            np.array([0.0, 0.5, 1.0], dtype=np.float32),
        )

        world_to_view = benchmark_env.getWorld2View2(
            np.eye(3, dtype=np.float32),
            np.zeros(3, dtype=np.float32),
        )
        np.testing.assert_allclose(
            world_to_view,
            np.eye(4, dtype=np.float32),
        )

        projection = benchmark_env.getProjectionMatrix(
            znear=0.1,
            zfar=10.0,
            fovX=math.pi / 2,
            fovY=math.pi / 2,
        )
        self.assertEqual(tuple(projection.shape), (4, 4))
        self.assertTrue(torch.isfinite(projection).all().item())

        rotation, translation = benchmark_env.extrinsic_rlbench_to_colmap(
            np.eye(4, dtype=np.float32)
        )
        self.assertEqual(rotation.shape, (3, 3))
        self.assertEqual(translation.shape, (3,))
        self.assertTrue(np.isfinite(rotation).all())
        self.assertTrue(np.isfinite(translation).all())

        camera_misc = {
            "front_camera_intrinsics": np.eye(3, dtype=np.float32),
            "front_camera_extrinsics": np.eye(4, dtype=np.float32),
            "front_camera_near": 0.1,
            "front_camera_far": 10.0,
        }
        low_dim_obs = SimpleNamespace(
            _observations=[SimpleNamespace(misc=camera_misc)]
        )
        pose = {
            "intrinsic": np.eye(3, dtype=np.float32),
            "extrinsic": np.eye(4, dtype=np.float32),
            "near": 0.1,
            "far": 10.0,
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            temp_path = Path(temp_dir)
            low_dim_obs_path = temp_path / "low_dim_obs.pkl"
            pose_path = temp_path / "pose.pkl"

            with low_dim_obs_path.open("wb") as file:
                pickle.dump(low_dim_obs, file)
            with pose_path.open("wb") as file:
                pickle.dump(pose, file)

            loaded_camera = benchmark_env.get_cam_param(
                str(low_dim_obs_path),
                "front",
            )
            loaded_pose = benchmark_env.get_cam_param_from_pkl(str(pose_path))

        np.testing.assert_array_equal(
            loaded_camera["intrinsics"],
            camera_misc["front_camera_intrinsics"],
        )
        np.testing.assert_array_equal(
            loaded_camera["extrinsics"],
            camera_misc["front_camera_extrinsics"],
        )
        self.assertEqual(loaded_camera["cam_name"], "front")
        self.assertEqual(loaded_camera["near"], 0.1)
        self.assertEqual(loaded_camera["far"], 10.0)

        np.testing.assert_array_equal(
            loaded_pose["intrinsics"],
            pose["intrinsic"],
        )
        np.testing.assert_array_equal(
            loaded_pose["extrinsics"],
            pose["extrinsic"],
        )
        self.assertEqual(loaded_pose["near"], 0.1)
        self.assertEqual(loaded_pose["far"], 10.0)

        expected_point_cloud = torch.ones((2, 2, 3))
        depth = torch.ones((2, 2))
        view = {
            "rlbench_cam_param_dict": {
                "extrinsics": np.eye(4, dtype=np.float32),
                "intrinsics": np.eye(3, dtype=np.float32),
            }
        }

        with mock.patch.object(
            benchmark_env.VisionSensor,
            "pointcloud_from_depth_and_camera_params",
            return_value=expected_point_cloud,
        ) as pointcloud_from_depth:
            actual_point_cloud = benchmark_env.convert_depth_to_pcd(
                depth,
                view,
            )

        self.assertIs(actual_point_cloud, expected_point_cloud)
        pointcloud_from_depth.assert_called_once_with(
            depth,
            view["rlbench_cam_param_dict"]["extrinsics"],
            view["rlbench_cam_param_dict"]["intrinsics"],
        )


if __name__ == "__main__":
    unittest.main()
