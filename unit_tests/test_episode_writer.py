"""Verify low-dimensional frames and task metadata output."""

import pickle
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from physmani_bench import episode_writer
from physmani_bench.episode_types import LowDimObsDemo, LowDimObservation


def read_saved_pickle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def make_observation(frame):
    return SimpleNamespace(
        gripper_pose=np.array(
            [frame, 0.25, 0.5, 0, 0, 0, 1],
            dtype=np.float32,
        ),
        gripper_open=float(1 - frame),
        joint_positions=np.arange(7, dtype=np.float32) + frame,
        gripper_joint_positions=np.array(
            [0.01, 0.02], dtype=np.float32
        ),
        misc={"frame_id": frame},
    )


class EpisodeWriterTest(unittest.TestCase):
    def test_low_dim_writer_preserves_previous_frames(self):
        demo = LowDimObsDemo()

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)

            for frame in range(2):
                obs = make_observation(frame)

                result = episode_writer.save_low_dim_obs(
                    obs, output_dir, demo
                )

                self.assertIs(result, demo)
                restored = read_saved_pickle(
                    output_dir / "low_dim_obs.pkl"
                )
                self.assertIsInstance(
                    restored, LowDimObsDemo
                )
                self.assertEqual(len(restored), frame + 1)

                for index in range(frame + 1):
                    actual = restored[index]
                    expected = make_observation(index)

                    self.assertIsInstance(
                        actual, LowDimObservation
                    )
                    self.assertEqual(
                        actual.gripper_open, expected.gripper_open
                    )
                    for name in ("gripper_pose", "joint_positions"):
                        actual_array = getattr(actual, name)
                        expected_array = getattr(expected, name)
                        np.testing.assert_array_equal(
                            actual_array, expected_array
                        )
                        self.assertEqual(
                            actual_array.dtype, expected_array.dtype
                        )

                    self.assertEqual(
                        set(actual.misc),
                        {"frame_id", "gripper_joint_positions"},
                    )
                    self.assertEqual(actual.misc["frame_id"], index)
                    np.testing.assert_array_equal(
                        actual.misc["gripper_joint_positions"],
                        expected.gripper_joint_positions,
                    )

    def test_metadata_filenames_and_contents_are_preserved(self):
        descriptions = ["Move the target.", "Reach the target."]
        target_states = [
            np.array([0.1, 0.2, 0.3], dtype=np.float32)
        ]

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)

            episode_writer.save_variation_number(
                np.int64(3), output_dir
            )
            episode_writer.save_variation_description(
                descriptions, output_dir
            )
            episode_writer.save_target_state(
                target_states, output_dir
            )

            self.assertEqual(
                {path.name for path in output_dir.iterdir()},
                {
                    "variation_number.pkl",
                    "variation_descriptions.pkl",
                    "target_state.pkl",
                },
            )

            variation = read_saved_pickle(
                output_dir / "variation_number.pkl"
            )
            self.assertIs(type(variation), int)
            self.assertEqual(variation, 3)

            self.assertEqual(
                read_saved_pickle(
                    output_dir / "variation_descriptions.pkl"
                ),
                descriptions,
            )

            restored_states = read_saved_pickle(
                output_dir / "target_state.pkl"
            )
            self.assertIsInstance(restored_states, list)
            self.assertEqual(len(restored_states), 1)
            np.testing.assert_array_equal(
                restored_states[0], target_states[0]
            )
            self.assertEqual(
                restored_states[0].dtype, target_states[0].dtype
            )

    def test_expert_info_creates_directory_and_preserves_other_frames(self):
        payloads = {
            frame: {
                "frame_id": frame,
                "array": np.arange(8, dtype=np.float32) + frame,
            }
            for frame in (0, 7)
        }

        with tempfile.TemporaryDirectory() as directory:
            episode_dir = Path(directory) / "episode"
            self.assertFalse(episode_dir.exists())

            for frame, payload in payloads.items():
                episode_writer.save_expert_info(
                    payload, episode_dir, frame
                )

            expert_dir = episode_dir / "expert_info"
            self.assertTrue(expert_dir.is_dir())
            self.assertEqual(
                {path.name for path in expert_dir.iterdir()},
                {"0.pkl", "7.pkl"},
            )

            for frame, expected in payloads.items():
                actual = read_saved_pickle(
                    expert_dir / f"{frame}.pkl"
                )
                self.assertEqual(set(actual), set(expected))
                self.assertEqual(actual["frame_id"], frame)
                np.testing.assert_array_equal(
                    actual["array"], expected["array"]
                )
                self.assertEqual(
                    actual["array"].dtype, expected["array"].dtype
                )

            replacement = {"replacement": True}
            episode_writer.save_expert_info(
                replacement, episode_dir, 7
            )

            self.assertEqual(
                read_saved_pickle(expert_dir / "7.pkl"),
                replacement,
            )
            preserved = read_saved_pickle(expert_dir / "0.pkl")
            self.assertEqual(preserved["frame_id"], 0)
            np.testing.assert_array_equal(
                preserved["array"], payloads[0]["array"]
            )
            self.assertEqual(
                {path.name for path in expert_dir.iterdir()},
                {"0.pkl", "7.pkl"},
            )

if __name__ == "__main__":
    unittest.main()