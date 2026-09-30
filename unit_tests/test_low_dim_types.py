"""Verify legacy pickle contents and current low-dimensional types."""

import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from physmani_bench import io_utils
from physmani_bench.episode_types import LowDimObsDemo, LowDimObservation


FIXTURE = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "low_dim_obs_legacy.pkl"
)


class LowDimTypesTest(unittest.TestCase):
    def assert_demo_contents(self, demo):
        self.assertIsInstance(demo, LowDimObsDemo)
        self.assertEqual(len(demo), 2)
        self.assertEqual(demo._expert_trajectories, [])

        for frame in range(2):
            with self.subTest(frame=frame):
                obs = demo[frame]
                self.assertIsInstance(obs, LowDimObservation)
                self.assertEqual(obs.gripper_open, float(1 - frame))

                expected_pose = np.array(
                    [frame, 0.25, 0.5, 0, 0, 0, 1],
                    dtype=np.float32,
                )
                expected_joints = np.arange(7, dtype=np.float32) + frame

                np.testing.assert_array_equal(
                    obs.gripper_pose, expected_pose
                )
                np.testing.assert_array_equal(
                    obs.joint_positions, expected_joints
                )
                self.assertEqual(obs.gripper_pose.dtype, np.float32)
                self.assertEqual(obs.joint_positions.dtype, np.float32)

                expected_misc = {
                    "front_camera_intrinsics": np.eye(3, dtype=np.float32),
                    "front_camera_extrinsics": np.eye(4, dtype=np.float32),
                    "frame_id": frame,
                    "gripper_joint_positions": (
                        np.array([0.01, 0.02], dtype=np.float32) + frame
                    ),
                }
                self.assertEqual(set(obs.misc), set(expected_misc))

                for key, expected in expected_misc.items():
                    if isinstance(expected, np.ndarray):
                        np.testing.assert_array_equal(
                            obs.misc[key], expected
                        )
                        self.assertEqual(
                            obs.misc[key].dtype, expected.dtype
                        )
                    else:
                        self.assertEqual(obs.misc[key], expected)

    def test_frozen_legacy_pickle_preserves_contents(self):
        payload = FIXTURE.read_bytes()
        self.assertIn(b"utils.common_utils", payload)
        self.assertIn(b"LowDimObsDemo", payload)
        self.assertIn(b"LowDimObservation", payload)

        demo = io_utils.read_pkl(FIXTURE)

        self.assert_demo_contents(demo)

    def test_written_demo_can_be_read_with_standard_pickle(self):
        demo = io_utils.read_pkl(FIXTURE)

        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "low_dim_obs.pkl"
            io_utils.write_pkl(demo, output)

            with output.open("rb") as stream:
                restored = pickle.load(stream)

        self.assert_demo_contents(restored)


if __name__ == "__main__":
    unittest.main()