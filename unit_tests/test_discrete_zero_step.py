"""Tests for the migrated DiscreteZeroStep action mode."""

import unittest

import numpy as np

from physmani_bench.env import DiscreteZeroStep


class FakeGripper:

    def __init__(self, open_amount):
        self.open_amount = open_amount
        self.actuate_calls = []
        self.grasped_objects = []
        self.release_count = 0

    def get_open_amount(self):
        return self.open_amount

    def actuate(self, action, velocity):
        self.actuate_calls.append((action, velocity))
        return True

    def grasp(self, graspable_object):
        self.grasped_objects.append(graspable_object)

    def release(self):
        self.release_count += 1


class FakePyRep:

    def __init__(self):
        self.step_count = 0

    def step(self):
        self.step_count += 1


class FakeTask:

    def __init__(self):
        self.graspable_objects = ["object_1", "object_2"]
        self.step_count = 0

    def get_graspable_objects(self):
        return self.graspable_objects

    def step(self):
        self.step_count += 1


class FakeScene:

    def __init__(self, open_amount):
        self.robot = type(
            "FakeRobot",
            (),
            {"gripper": FakeGripper(open_amount)},
        )()
        self.pyrep = FakePyRep()
        self.task = FakeTask()


class DiscreteZeroStepTest(unittest.TestCase):

    def test_action_preserves_zero_task_steps(self):
        close_scene = FakeScene([1.0, 1.0])
        DiscreteZeroStep().action(
            close_scene,
            np.array([0.0], dtype=np.float32),
        )

        self.assertEqual(
            close_scene.robot.gripper.actuate_calls,
            [(0.0, 0.2)],
        )
        self.assertEqual(
            close_scene.robot.gripper.grasped_objects,
            ["object_1", "object_2"],
        )
        self.assertEqual(
            close_scene.robot.gripper.release_count,
            0,
        )
        self.assertEqual(close_scene.pyrep.step_count, 1)
        self.assertEqual(close_scene.task.step_count, 0)

        open_scene = FakeScene([0.0, 0.0])
        DiscreteZeroStep().action(
            open_scene,
            np.array([1.0], dtype=np.float32),
        )

        self.assertEqual(
            open_scene.robot.gripper.actuate_calls,
            [(1.0, 0.2)],
        )
        self.assertEqual(
            open_scene.robot.gripper.grasped_objects,
            [],
        )
        self.assertEqual(
            open_scene.robot.gripper.release_count,
            1,
        )
        self.assertEqual(open_scene.pyrep.step_count, 11)
        self.assertEqual(open_scene.task.step_count, 0)

        no_op_scene = FakeScene([1.0, 1.0])
        DiscreteZeroStep().action(
            no_op_scene,
            np.array([1.0], dtype=np.float32),
        )

        self.assertEqual(
            no_op_scene.robot.gripper.actuate_calls,
            [],
        )
        self.assertEqual(
            no_op_scene.robot.gripper.grasped_objects,
            [],
        )
        self.assertEqual(
            no_op_scene.robot.gripper.release_count,
            0,
        )
        self.assertEqual(no_op_scene.pyrep.step_count, 0)
        self.assertEqual(no_op_scene.task.step_count, 0)


if __name__ == "__main__":
    unittest.main()