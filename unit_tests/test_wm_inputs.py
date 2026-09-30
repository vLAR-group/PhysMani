"""Check recorded observations against the online WM input contract."""

from collections import Counter
from pathlib import Path
import unittest

import numpy as np
import torch
from pyrep.objects import VisionSensor

from physmani_bench.env import transform
from physmani_bench.episode_io import EpisodeReader
from physmani_bench.io_utils import read_image, read_pkl
from physmani_wm.world_model import WorldModel


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "eval_logs/physmani_data_20260919_113542_100634"
CAMERAS = ("front", "8", "16", "36")


def load_wm_frame(episode, frame_id):
    """Load a recorded frame using online normalization and geometry."""
    episode = Path(episode)
    params = EpisodeReader.get_cam_param_dict(CAMERAS, str(episode))
    observation = read_pkl(episode / "low_dim_obs.pkl")[frame_id]
    state = {"rgb": [], "depth": [], "pc": [], "mask": []}

    for camera in CAMERAS:
        if camera == "front":
            rgb_path = episode / f"front_rgb/{frame_id}.png"
        else:
            rgb_path = episode / f"nerf_data/{frame_id}/images/{camera}.png"

        depth = EpisodeReader.read_depth_data(
            episode, camera, frame_id, params
        ).numpy()
        calibration = params[camera]

        state["rgb"].append(read_image(rgb_path))
        state["depth"].append(
            np.repeat(depth[..., None], 3, axis=-1)
        )
        state["pc"].append(
            VisionSensor.pointcloud_from_depth_and_camera_params(
                depth,
                calibration["extrinsics"],
                calibration["intrinsics"],
            )
        )
        state["mask"].append(
            EpisodeReader.read_mask_data(
                episode, camera, frame_id
            ).numpy().astype(np.float32) / 255.0
        )

    height, width = state["rgb"][0].shape[:2]
    transformed = transform(state, augmentation=False)
    transformed = transformed.reshape(
        4, len(CAMERAS), 3, height, width
    ).permute(1, 0, 2, 3, 4)

    gripper = np.concatenate([
        observation.gripper_pose,
        [observation.gripper_open],
    ])
    inputs = {
        "rgb": transformed[:, 0].unsqueeze(0),
        "depth": transformed[:, 1, :1].unsqueeze(0),
        "pcd": transformed[:, 2].unsqueeze(0),
        "mask": transformed[:, 3].unsqueeze(0),
        "gripper": torch.as_tensor(
            gripper, dtype=torch.float32
        ).unsqueeze(0),
    }
    return inputs, params


@unittest.skipUnless(
    FIXTURE.is_dir(),
    "Requires the recorded 32-episode S3 fixture.",
)
class WorldModelInputTest(unittest.TestCase):
    def test_first_frames_preserve_online_input_contract(self):
        episodes = sorted(
            path.parent for path in FIXTURE.rglob("low_dim_obs.pkl")
        )
        self.assertEqual(len(episodes), 32)
        counts = Counter(episode.parents[3].name for episode in episodes)
        self.assertEqual(len(counts), 16)
        self.assertEqual(set(counts.values()), {2})

        expected_shapes = {
            "rgb": (1, 4, 3, 256, 256),
            "pcd": (1, 4, 3, 256, 256),
            "depth": (1, 4, 1, 256, 256),
            "mask": (1, 4, 3, 256, 256),
            "gripper": (1, 8),
        }

        for episode in episodes:
            with self.subTest(episode=str(episode.relative_to(FIXTURE))):
                inputs, params = load_wm_frame(episode, 0)

                for name, shape in expected_shapes.items():
                    tensor = inputs[name]
                    self.assertEqual(tuple(tensor.shape), shape)
                    self.assertEqual(tensor.dtype, torch.float32)
                    self.assertTrue(torch.isfinite(tensor).all().item())

                self.assertGreaterEqual(inputs["rgb"].min().item(), -1.0)
                self.assertLessEqual(inputs["rgb"].max().item(), 1.0)
                self.assertGreaterEqual(inputs["mask"].min().item(), 0.0)
                self.assertLessEqual(inputs["mask"].max().item(), 1.0)

                for index, camera in enumerate(CAMERAS):
                    calibration = params[camera]
                    depth = inputs["depth"][0, index, 0]
                    self.assertGreaterEqual(
                        depth.min().item(),
                        float(calibration["near"]) - 1e-5,
                    )
                    self.assertLessEqual(
                        depth.max().item(),
                        float(calibration["far"]) + 1e-5,
                    )
                    for name, shape in (
                        ("intrinsics", (3, 3)),
                        ("extrinsics", (4, 4)),
                    ):
                        matrix = np.asarray(calibration[name])
                        self.assertEqual(matrix.shape, shape)
                        self.assertTrue(np.isfinite(matrix).all())

                # Construct only the camera wrapper; do not initialize FreeGave.
                world = WorldModel(
                    logger=None,
                    device=torch.device("cpu"),
                    episode_dir=episode,
                    cam_names=list(CAMERAS),
                    bool_wm_predict_velmappc=True,
                )
                self.assertIsNone(world._model)
                self.assertEqual(
                    [view["cam_name"] for view in world._views_dict["views"]],
                    list(CAMERAS),
                )
                for name, shape in (
                    ("Ks", (4, 3, 3)),
                    ("viewmats", (4, 4, 4)),
                ):
                    matrix = world._views_dict[name]
                    self.assertEqual(tuple(matrix.shape), shape)
                    self.assertTrue(torch.isfinite(matrix).all().item())


if __name__ == "__main__":
    unittest.main(verbosity=2)