"""Tests for the benchmark Mover compatibility boundary."""

import unittest

import numpy as np

from physmani_bench.env import Mover


class FakeTask:

    def __init__(self):
        self.received_action = None

    def step(self, action):
        self.received_action = action.copy()
        return "fake_obs", 1.25, True


class MoverTest(unittest.TestCase):

    def test_appends_collision_flag_without_mutating_input(self):
        task = FakeTask()
        env = object()
        mover = Mover(task, env)

        action = np.arange(8, dtype=np.float32)
        action_before = action.copy()

        result = mover(action)

        expected_action = np.ones(9)
        expected_action[:-1] = action_before

        self.assertIs(mover._task, task)
        self.assertIs(mover._env, env)
        np.testing.assert_array_equal(action, action_before)
        np.testing.assert_array_equal(task.received_action, expected_action)
        self.assertEqual(result, ("fake_obs", 1.25, True, []))


if __name__ == "__main__":
    unittest.main()
