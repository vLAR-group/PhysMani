import unittest
from types import SimpleNamespace

import numpy as np

from physmani_bench.env import _is_stopped, keypoint_discovery


def make_demo(gripper_states, velocity=1.0):
    return [
        SimpleNamespace(
            gripper_open=state,
            joint_velocities=np.full(7, velocity, dtype=float),
        )
        for state in gripper_states
    ]


class KeypointDiscoveryTest(unittest.TestCase):

    def test_stopping_conditions_and_boundary_indices(self):
        demo = make_demo([1] * 6, velocity=0.05)
        self.assertTrue(_is_stopped(demo, 2, demo[2], 0, 0.1))
        self.assertFalse(_is_stopped(demo, 2, demo[2], 1, 0.1))
        self.assertFalse(_is_stopped(demo, 2, demo[2], 0, 0.01))
        self.assertFalse(_is_stopped(demo, 4, demo[4], 0, 0.1))
        self.assertFalse(_is_stopped(demo, 5, demo[5], 0, 0.1))

        for changed_index in (0, 1, 3):
            with self.subTest(changed_index=changed_index):
                changed = make_demo([1] * 6, velocity=0.0)
                changed[changed_index].gripper_open = 0
                self.assertFalse(
                    _is_stopped(changed, 2, changed[2], 0, 0.1)
                )

        early = make_demo([0, 0, 0, 1, 1, 1], velocity=0.0)
        self.assertTrue(_is_stopped(early, 0, early[0], 0, 0.1))

    def test_keypoint_selection_preserves_existing_rules(self):
        cases = [
            ("moving", make_demo([1] * 6), 0.1, [5]),
            (
                "gripper_changes",
                make_demo([1, 1, 0, 0, 1, 1, 1, 1]),
                0.1,
                [2, 4, 7],
            ),
            (
                "adjacent_to_final",
                make_demo([1, 1, 1, 1, 0, 0]),
                0.1,
                [5],
            ),
            ("stop_cooldown", make_demo([1] * 13, 0.05), 0.1, [5, 10, 12]),
            ("stricter_threshold", make_demo([1] * 13, 0.05), 0.01, [12]),
            ("single_frame", make_demo([1]), 0.1, []),
        ]
        for name, demo, delta, expected in cases:
            with self.subTest(case=name):
                self.assertEqual(
                    keypoint_discovery(demo, stopping_delta=delta),
                    expected,
                )


if __name__ == "__main__":
    unittest.main()