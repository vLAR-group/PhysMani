"""Verify four-camera observation files and calibration."""

import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
from PIL import Image
from rlbench.backend.const import DEPTH_SCALE

from physmani_bench import episode_writer


class ObservationWriterTest(unittest.TestCase):
    def test_four_camera_images_depth_masks_and_calibration(self):
        frame_id = 7
        camera_names = ("front", "8", "16", "36", "ignored")
        obs = SimpleNamespace()
        sensors = []
        expected_images = {}
        expected_poses = {}

        for index, name in enumerate(camera_names[:-1]):
            rgb = (
                np.arange(12).reshape(2, 2, 3) + index * 20
            ).astype(np.uint8)
            mask_pixels = np.array(
                [
                    [[0, 128, 255], [255, 0, 128]],
                    [[128, 255, 0], [0, 0, 255]],
                ],
                dtype=np.uint8,
            )
            mask_pixels = np.roll(mask_pixels, index, axis=2)

            encoded_depth = np.array(
                [[1, 256], [65536, 66051]],
                dtype=np.uint32,
            ) + index
            depth = encoded_depth.astype(np.float64) / DEPTH_SCALE
            depth_pixels = np.stack(
                [
                    (encoded_depth >> 16) & 255,
                    (encoded_depth >> 8) & 255,
                    encoded_depth & 255,
                ],
                axis=-1,
            ).astype(np.uint8)

            prefix = "front" if name == "front" else f"cam{name}"
            setattr(obs, f"{prefix}_rgb", rgb)
            setattr(obs, f"{prefix}_depth", depth)
            setattr(
                obs,
                f"{prefix}_mask",
                mask_pixels.astype(np.float64) / 255.0,
            )

            if name == "front":
                expected_images.update({
                    f"front_rgb/{frame_id}.png": rgb,
                    f"front_depth/{frame_id}.png": depth_pixels,
                    f"front_mask/{frame_id}.png": mask_pixels,
                })
                continue

            root = f"nerf_data/{frame_id}"
            expected_images.update({
                f"{root}/images/{name}.png": rgb,
                f"{root}/depths/{name}.png": depth_pixels,
                f"{root}/masks/{name}.png": mask_pixels,
            })

            intrinsic = np.array(
                [
                    [100 + index, 0, 0.5],
                    [0, 110 + index, 0.5],
                    [0, 0, 1],
                ],
                dtype=np.float64,
            )
            extrinsic = np.eye(4)
            extrinsic[:3, 3] = [index, index + 0.25, index + 0.5]
            calibration = {
                "intrinsic": intrinsic,
                "extrinsic": extrinsic,
                "near": 0.01 * (index + 1),
                "far": 1.0 + index,
            }
            expected_poses[f"{root}/poses/{name}.pkl"] = calibration

            sensor = Mock()
            sensor.get_name.return_value = name
            sensor.get_intrinsic_matrix.return_value = intrinsic
            sensor.get_matrix.return_value = extrinsic
            sensor.get_near_clipping_plane.return_value = calibration["near"]
            sensor.get_far_clipping_plane.return_value = calibration["far"]
            sensors.append(sensor)

        # Require camera lookup by name rather than input order.
        sensors.reverse()

        with tempfile.TemporaryDirectory() as directory:
            episode = Path(directory) / "episode"
            episode_writer.save_observations(
                obs,
                episode,
                frame_id,
                camera_names,
                sensors,
                [object() for _ in sensors],
            )

            actual_files = {
                path.relative_to(episode).as_posix()
                for path in episode.rglob("*")
                if path.is_file()
            }
            self.assertEqual(
                actual_files,
                set(expected_images) | set(expected_poses),
            )

            for relative_path, expected in expected_images.items():
                with self.subTest(file=relative_path):
                    with Image.open(episode / relative_path) as image:
                        actual = np.array(image)
                    self.assertEqual(actual.dtype, np.dtype("uint8"))
                    np.testing.assert_array_equal(actual, expected)

            for relative_path, expected in expected_poses.items():
                with self.subTest(file=relative_path):
                    with (episode / relative_path).open("rb") as stream:
                        actual = pickle.load(stream)
                    self.assertEqual(set(actual), set(expected))
                    for key in ("intrinsic", "extrinsic"):
                        np.testing.assert_array_equal(
                            actual[key], expected[key]
                        )
                        self.assertEqual(
                            actual[key].dtype, expected[key].dtype
                        )
                    for key in ("near", "far"):
                        self.assertEqual(actual[key], expected[key])


if __name__ == "__main__":
    unittest.main()