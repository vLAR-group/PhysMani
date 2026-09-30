"""Tests for expert task dispatch without starting the simulator."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

from physmani_bench.collect import get_expert_info


class ExpertDispatchTest(unittest.TestCase):


    def test_dispatch_preserves_result_and_disables_planning_first(self):
        for name in (
            "beat_the_rotating_buzz",
            "moving_basketball_in_hoop_high_speed",
        ):
            with self.subTest(task=name):
                task = SimpleNamespace(name=name, disable_expert_plan=Mock())
                result = {"trajectory": object(), "stage": 2}

                def dispatch(received_task, bool_return_path):
                    task.disable_expert_plan.assert_called_once_with()
                    self.assertIs(received_task, task)
                    self.assertFalse(bool_return_path)
                    return result

                module_name = "rlbench.tasks." + name
                module = ModuleType(module_name)
                module.get_expert_info = Mock(side_effect=dispatch)
                with patch.dict(sys.modules, {module_name: module}):
                    self.assertIs(get_expert_info(task), result)
                module.get_expert_info.assert_called_once_with(
                    task, bool_return_path=False
                )

    def test_high_speed_limits_are_enforced(self):
        name = "beat_the_rotating_buzz_high_speed"
        module_name = "rlbench.tasks." + name
        for velocity, acceleration, valid in (
            (3, 12, True),
            (2, 12, False),
            (3, 11, False),
        ):
            with self.subTest(velocity=velocity, acceleration=acceleration):
                arm = SimpleNamespace(
                    max_velocity=velocity, max_acceleration=acceleration
                )
                task = SimpleNamespace(
                    name=name,
                    robot=SimpleNamespace(arm=arm),
                    disable_expert_plan=Mock(),
                )
                module = ModuleType(module_name)
                result = {"trajectory": object(), "stage": 1}
                module.get_expert_info = Mock(return_value=result)
                with patch.dict(sys.modules, {module_name: module}):
                    if valid:
                        self.assertIs(get_expert_info(task), result)
                        module.get_expert_info.assert_called_once_with(
                            task, bool_return_path=False
                        )
                    else:
                        with self.assertRaisesRegex(
                            AssertionError, "max_velocity"
                        ):
                            get_expert_info(task)
                        module.get_expert_info.assert_not_called()
                task.disable_expert_plan.assert_called_once_with()

    def test_unknown_task_is_rejected(self):
        task = SimpleNamespace(
            name="unknown_task", disable_expert_plan=Mock()
        )
        with self.assertRaisesRegex(ValueError, "Invalid task name"):
            get_expert_info(task)
        task.disable_expert_plan.assert_not_called()


if __name__ == "__main__":
    unittest.main()
