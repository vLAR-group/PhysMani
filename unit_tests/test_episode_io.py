import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from PIL import Image
from rlbench.backend.const import DEPTH_SCALE

from physmani_bench import episode_io


class EpisodeReaderTest(unittest.TestCase):
    def test_four_camera_episode_reading(self):
        reader = episode_io.EpisodeReader
        cameras = ("front", "8", "16", "36")
        calibration = {
            "extrinsics": np.eye(4),
            "intrinsics": np.eye(3),
            "near": 0.1,
            "far": 1.1,
        }
        rgb = np.arange(12, dtype=np.uint8).reshape(2, 2, 3) * 20
        mask = np.arange(12, dtype=np.uint8).reshape(2, 2, 3)
        encoded = np.array([[0, 1000], [2000, 3000]], dtype=np.uint32)
        raw_depth = np.stack([
            (encoded >> 16) & 255,
            (encoded >> 8) & 255,
            encoded & 255,
        ], axis=-1).astype(np.uint8)
        expected_depth = 0.1 + encoded.astype(np.float32) / DEPTH_SCALE
        expected_pcd = np.stack([
            expected_depth * np.array([[0, 1], [0, 1]]),
            expected_depth * np.array([[0, 0], [1, 1]]),
            expected_depth,
        ], axis=-1)

        with tempfile.TemporaryDirectory() as directory:
            episode = Path(directory)
            misc = {
                "front_camera_" + key: value
                for key, value in calibration.items()
            }
            with (episode / "low_dim_obs.pkl").open("wb") as stream:
                pickle.dump([SimpleNamespace(misc=misc)], stream)

            for camera in cameras:
                for folder, suffix, data in (
                    ("images", "rgb", rgb),
                    ("depths", "depth", raw_depth),
                    ("masks", "mask", mask),
                ):
                    if camera == "front":
                        path = episode / f"front_{suffix}/0.png"
                    else:
                        path = episode / f"nerf_data/0/{folder}/{camera}.png"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(data).save(path)
                if camera != "front":
                    path = episode / f"nerf_data/0/poses/{camera}.pkl"
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with path.open("wb") as stream:
                        pickle.dump({
                            "extrinsic": calibration["extrinsics"],
                            "intrinsic": calibration["intrinsics"],
                            "near": calibration["near"],
                            "far": calibration["far"],
                        }, stream)

            params = reader.get_cam_param_dict(cameras, str(episode))
            for camera in cameras:
                with self.subTest(camera=camera):
                    for key, expected in calibration.items():
                        np.testing.assert_array_equal(
                            params[camera][key], expected)
                    np.testing.assert_allclose(
                        reader.read_rgb_data(episode, camera, 0).numpy(),
                        rgb / 255.0 * 2 - 1,
                    )
                    np.testing.assert_array_equal(
                        reader.read_mask_data(episode, camera, 0).numpy(),
                        mask,
                    )
                    np.testing.assert_array_equal(
                        reader.read_depth_data(
                            episode, camera, 0, params, True).numpy(),
                        raw_depth,
                    )
                    depth = reader.read_depth_data(
                        episode, camera, 0, params)
                    self.assertEqual(depth.dtype, torch.float32)
                    np.testing.assert_allclose(depth.numpy(), expected_depth)
                    for supplied_depth in (None, raw_depth):
                        pcd = reader.read_pcd_data(
                            episode, camera, 0, params, supplied_depth)
                        self.assertEqual(pcd.dtype, torch.float32)
                        np.testing.assert_allclose(pcd.numpy(), expected_pcd)

            with self.assertRaises(AssertionError):
                reader.get_cam_param_dict(("wrist",), str(episode))


if __name__ == "__main__":
    unittest.main()