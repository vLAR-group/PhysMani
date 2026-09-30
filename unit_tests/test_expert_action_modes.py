"""Regression tests for benchmark action execution helpers."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from physmani_bench import env


class ExpertActionModesTest(unittest.TestCase):

    def test_empty_path_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "no points"):
            env.get_action_traj(SimpleNamespace(_path_points=[]))

    def test_arm_gripper_budget_and_early_success(self):
        action = np.array([0.1, 0.2, 0.3, 0, 0, 0, 1, 0, 1])
        original = action.copy()
        for success in (False, True):
            with self.subTest(success=success):
                arm = Mock()
                arm.action_shape.return_value = (7,)
                arm.action.return_value = 2
                gripper = Mock()
                scene = Mock()
                scene.task.success.return_value = (success, False)
                mode = env.MoveArmThenGripperFixedSteps(arm, gripper)

                with np.printoptions():
                    mode.action(scene, action, N=5)

                arm.action.assert_called_once()
                args, kwargs = arm.action.call_args
                self.assertIs(args[0], scene)
                np.testing.assert_array_equal(args[1], action[:7])
                self.assertTrue(args[2])
                self.assertEqual(kwargs, {"N": 4})
                np.testing.assert_array_equal(action, original)

                expected_steps = 0 if success else 3
                self.assertEqual(scene.step.call_count, expected_steps)
                self.assertEqual(
                    scene.task.logger.log_demo.call_count, expected_steps
                )
                if success:
                    gripper.action.assert_not_called()
                else:
                    gripper.action.assert_called_once()
                    args, kwargs = gripper.action.call_args
                    self.assertIs(args[0], scene)
                    np.testing.assert_array_equal(args[1], action[7:8])
                    self.assertEqual(kwargs, {})

    def test_planned_path_returns_remaining_budget(self):
        scene = Mock()
        scene.task.success.return_value = (False, False)
        path = Mock()
        path.step.return_value = True
        scene.robot.arm.get_path.return_value = path
        poses = np.zeros((12, 7))
        poses[:, 0] = np.arange(12) * 0.02
        poses[:, 6] = 1.0
        joints = np.arange(24).reshape(12, 2)
        action = np.array([0.1, 0.2, 0.3, 0, 0, 0, 1.0])
        mode = env.EndEffectorPoseViaPlanningFixedSteps()
        mode._absolute_mode = True
        mode._frame = "world"
        mode._callable_each_step = None

        with patch.object(mode, "_quick_boundary_check") as boundary:
            with patch.object(
                env, "get_action_traj", return_value=(poses, joints)
            ) as extract:
                remaining = mode.action(scene, action, N=4)

        boundary.assert_called_once_with(scene, action)
        extract.assert_called_once_with(path)
        scene.robot.arm.get_path.assert_called_once()
        np.testing.assert_array_equal(
            path._path_points, joints[10:].reshape(-1)
        )
        path.step.assert_called_once_with()
        scene.step.assert_called_once_with()
        scene.task.logger.log_demo.assert_called_once()
        self.assertEqual(remaining, 3)


if __name__ == "__main__":
    unittest.main()
