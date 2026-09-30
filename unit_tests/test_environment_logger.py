"""Verify provenance callbacks without network or simulator activity."""

import sys
import unittest
from unittest.mock import Mock, patch

from physmani_bench.rlbench_env import RLBenchEnv


class StopBeforeSimulator(Exception):
    pass


class EnvironmentLoggerTest(unittest.TestCase):
    def make_env(self, **kwargs):
        module = sys.modules[RLBenchEnv.__module__]
        with patch.multiple(
            module,
            Environment=Mock(),
            MoveArmThenGripperFixedSteps=Mock(),
            EndEffectorPoseViaPlanningFixedSteps=Mock(),
            DiscreteZeroStep=Mock(),
        ), patch.object(RLBenchEnv, "create_obs_config"):
            return RLBenchEnv(data_path="unused", **kwargs)

    def evaluate(self, env):
        return env.evaluate_task_on_multiple_variations(
            task_str="example_task",
            max_steps=1,
            num_variations=1,
            num_demos=1,
            actioner=None,
            vis_save_dir="unused/logs",
        )

    def test_constructor_stores_callback_without_calling_it(self):
        callback = Mock()
        env = self.make_env(environment_logger=callback)
        default_env = self.make_env()
        self.assertIs(env._environment_logger, callback)
        self.assertIsNone(default_env._environment_logger)
        callback.assert_not_called()
        env.env.launch.assert_not_called()
        default_env.env.launch.assert_not_called()

    def test_callback_receives_arguments_before_launch(self):
        events = []
        callback = Mock(side_effect=lambda *args: events.append("log"))
        env = self.make_env(environment_logger=callback)

        def stop_at_launch():
            events.append("launch")
            raise StopBeforeSimulator()

        env.env.launch.side_effect = stop_at_launch
        with self.assertRaises(StopBeforeSimulator):
            self.evaluate(env)

        callback.assert_called_once_with("example_task", "unused/logs")
        self.assertEqual(events, ["log", "launch"])

    def test_missing_callback_reaches_launch(self):
        env = self.make_env()
        env.env.launch.side_effect = StopBeforeSimulator()
        with self.assertRaises(StopBeforeSimulator):
            self.evaluate(env)
        env.env.launch.assert_called_once_with()

    def test_callback_error_propagates_before_launch(self):
        error = RuntimeError("Provenance failed")
        callback = Mock(side_effect=error)
        env = self.make_env(environment_logger=callback)

        with self.assertRaises(RuntimeError) as caught:
            self.evaluate(env)

        self.assertIs(caught.exception, error)
        callback.assert_called_once_with("example_task", "unused/logs")
        env.env.launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()