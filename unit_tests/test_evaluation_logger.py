"""Verify evaluation logging without launching simulation."""

import ast
import inspect
import json
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from physmani_policy import evaluate as evaluate_policy
from physmani_bench.rlbench_env import RLBenchEnv
from physmani_bench.logger import BenchmarkLogger


class EvaluationLoggerTest(unittest.TestCase):
    def test_entrypoint_preserves_episode_logging_and_timing(self):
        entry_tree = ast.parse(
            Path(evaluate_policy.__file__).read_text()
        )
        env_calls = [
            node for node in ast.walk(entry_tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "RLBenchEnv"
        ]
        self.assertEqual(len(env_calls), 1)
        env_code = compile(
            ast.Expression(body=env_calls[0]),
            evaluate_policy.__file__,
            "eval",
        )

        method = RLBenchEnv._evaluate_task_on_one_variation
        method_tree = ast.parse(
            textwrap.dedent(inspect.getsource(method))
        )
        logger_assignments = [
            node for node in ast.walk(method_tree)
            if isinstance(node, ast.Assign)
            and any(
                isinstance(target, ast.Name)
                and target.id == "logger"
                for target in node.targets
            )
        ]
        self.assertEqual(len(logger_assignments), 1)
        logger_code = compile(
            ast.Module(
                body=logger_assignments,
                type_ignores=[],
            ),
            inspect.getfile(method),
            "exec",
        )

        env_module = sys.modules[RLBenchEnv.__module__]
        args = SimpleNamespace(
            data_dir="unused",
            image_size="256,256",
            headless=1,
            cameras=("front",),
            collision_checking=0,
            bool_expert_actioner=0,
        )
        entry_namespace = dict(vars(evaluate_policy))
        entry_namespace["args"] = args

        simulator = Mock()
        with patch.multiple(
            env_module,
            Environment=simulator,
            MoveArmThenGripperFixedSteps=Mock(),
            EndEffectorPoseViaPlanningFixedSteps=Mock(),
            DiscreteZeroStep=Mock(),
        ), patch.object(RLBenchEnv, "create_obs_config"):
            env = eval(env_code, entry_namespace)

        simulator.return_value.launch.assert_not_called()

        for enabled in (False, True):
            with self.subTest(collection_enabled=enabled):
                with tempfile.TemporaryDirectory() as directory:
                    namespace = dict(vars(env_module))
                    namespace.update(
                        self=env,
                        vis_save_dir=directory,
                        task_str="beat_the_rotating_buzz",
                        variation=2,
                        real_episode_dir=Path("episode3"),
                        bool_use_expert_action=enabled,
                    )
                    exec(logger_code, namespace)
                    logger = namespace["logger"]

                    expected_dir = (
                        Path(directory)
                        / "beat_the_rotating_buzz"
                        / "variation2"
                        / "episode3"
                    )
                    self.assertIs(type(logger), BenchmarkLogger)
                    self.assertEqual(logger.log_dir, expected_dir)
                    self.assertIs(logger.bool_enable, enabled)

                    with patch(
                        "physmani_bench.logger.torch.cuda.is_available",
                        return_value=False,
                    ), patch(
                        "physmani_bench.logger.time.time",
                        side_effect=[10.0, 10.25],
                    ):
                        logger.tik("render")
                        logger.tok("render")

                    self.assertEqual(logger._t0_dict, {})
                    logger.log("reward", 1.0)
                    logger.save()

                    expected_metrics = {"reward": [1.0]}
                    if enabled:
                        expected_metrics["time_render"] = [0.25]

                    metrics = json.loads(
                        (expected_dir / "metric_dict.json").read_text(
                            encoding="utf-8"
                        )
                    )
                    self.assertEqual(metrics, expected_metrics)


if __name__ == "__main__":
    unittest.main()