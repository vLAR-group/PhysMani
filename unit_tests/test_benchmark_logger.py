"""Verify benchmark metrics and collection output."""

import json
import tempfile
import unittest
from pathlib import Path
import pickle
from types import SimpleNamespace
from unittest.mock import call, patch

import numpy as np
from physmani_bench.logger import BenchmarkLogger


class BenchmarkLoggerTest(unittest.TestCase):
    logger_class = BenchmarkLogger

    def test_metrics_are_saved_with_collection_enabled_or_disabled(self):
        for enabled in (False, True):
            with self.subTest(collection_enabled=enabled):
                with tempfile.TemporaryDirectory() as directory:
                    log_dir = Path(directory) / "logs"
                    logger = self.logger_class(log_dir, bool_enable=enabled)

                    logger.log("reward", 1.0)
                    logger.log("reward", 0.0)
                    logger.log("success", True)
                    logger.save()

                    output = log_dir / "metric_dict.json"
                    data = json.loads(output.read_text(encoding="utf-8"))

                    self.assertEqual(
                        data,
                        {
                            "reward": [1.0, 0.0],
                            "success": [True],
                        },
                    )

    def test_save_uses_the_requested_output_path(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            log_dir = root / "logs"
            logger = self.logger_class(log_dir, bool_enable=False)
            output = root / "custom_metrics.json"

            logger.log("reward", 1.25)
            logger.save(str(output))

            data = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(data, {"reward": [1.25]})
            self.assertFalse((log_dir / "metric_dict.json").exists())

    def test_disabled_collection_does_not_write_demo_files(self):
        with tempfile.TemporaryDirectory() as directory:
            log_dir = Path(directory) / "logs"
            logger = self.logger_class(log_dir, bool_enable=False)

            logger.log_demo(
                obs=None,
                scene=None,
                task=None,
                action=None,
            )

            self.assertEqual(list(log_dir.iterdir()), [])

    @patch("physmani_bench.logger.visualize_demo_data")
    @patch("physmani_bench.env.update_obs")
    @patch("physmani_bench.logger.get_expert_info")
    def test_enabled_collection_preserves_frames_and_visualization_interval(
        self, get_expert_info, update_obs, visualize
    ):
        expert_info = {"stage": "test"}
        get_expert_info.return_value = expert_info
        task = SimpleNamespace(
            variation=2,
            real_episode_dir=Path("episode3"),
            step_id=1,
            cam_names=("front",),
            camera_list=[],
            camera_mask_list=[],
            descriptions=["Reach the target."],
            var2target_state_list=[[0.1, 0.2, 0.3]],
        )

        with tempfile.TemporaryDirectory() as directory:
            logger = self.logger_class(Path(directory) / "logs", bool_enable=True)
            episode = logger.log_dir / "demo" / "episode3"

            for frame in range(6):
                task.step_id = frame + 1
                obs = SimpleNamespace(
                    front_rgb=np.full(
                        (2, 2, 3), frame, dtype=np.uint8
                    ),
                    front_depth=np.full(
                        (2, 2), 0.25, dtype=np.float32
                    ),
                    front_mask=np.zeros(
                        (2, 2, 3), dtype=np.float32
                    ),
                    gripper_pose=np.array(
                        [frame, 0.25, 0.5, 0, 0, 0, 1],
                        dtype=np.float32,
                    ),
                    gripper_open=1.0,
                    joint_positions=np.arange(7, dtype=np.float32),
                    gripper_joint_positions=np.array(
                        [0.01, 0.02], dtype=np.float32
                    ),
                    misc={"frame_id": frame},
                )
                logger.log_demo(obs, None, task, None)

            def read_artifact(relative_path):
                with (episode / relative_path).open("rb") as stream:
                    return pickle.load(stream)

            demo = read_artifact("low_dim_obs.pkl")
            self.assertEqual(len(demo), 6)
            self.assertEqual(len(logger.low_dim_obs_demo), 6)
            for frame in range(6):
                self.assertEqual(demo[frame].misc["frame_id"], frame)
                self.assertEqual(demo[frame].gripper_pose[0], frame)
                self.assertEqual(
                    read_artifact(f"expert_info/{frame}.pkl"),
                    expert_info,
                )

            metadata = {
                "variation_number.pkl": task.variation,
                "variation_descriptions.pkl": task.descriptions,
                "target_state.pkl": task.var2target_state_list,
            }
            for filename, expected in metadata.items():
                self.assertEqual(read_artifact(filename), expected)

            for folder in ("front_rgb", "front_depth", "front_mask"):
                self.assertEqual(
                    {path.name for path in (episode / folder).iterdir()},
                    {f"{frame}.png" for frame in range(6)},
                )
            self.assertEqual(
                {path.name for path in (episode / "expert_info").iterdir()},
                {f"{frame}.pkl" for frame in range(6)},
            )

            self.assertEqual(
                get_expert_info.call_args_list,
                [call(task)] * 6,
            )
            self.assertEqual(update_obs.call_count, 6)
            update_obs.assert_called_with(
                obs,
                camera_names=task.cam_names,
                cam_list=task.camera_list,
                cam_mask_list=task.camera_mask_list,
            )
            self.assertEqual(
                visualize.call_args_list,
                [
                    call(
                        episode_dir=episode,
                        frame_id=frame,
                        vis_dir=episode / "vis",
                        camera_names=task.cam_names,
                    )
                    for frame in (0, 5)
                ],
            )


if __name__ == "__main__":
    unittest.main()
