"""Verify world-model injection without starting models or simulation."""

import ast
import inspect
import sys
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from physmani_bench.rlbench_env import RLBenchEnv


class WorldModelFactoryTest(unittest.TestCase):
    def setUp(self):
        method = RLBenchEnv._evaluate_task_on_one_variation
        tree = ast.parse(textwrap.dedent(inspect.getsource(method)))
        branch = next(
            node for node in ast.walk(tree)
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "bool_world_server"
        )
        self.branch_code = compile(
            ast.Module(body=[branch], type_ignores=[]),
            inspect.getfile(method),
            "exec",
        )
        self.expected = dict(
            logger=object(),
            device="cpu",
            episode_dir=Path("unused/episode"),
            cam_names=("front", "8", "16", "36"),
            num_init_gaussian=25000,
            max_iter_cano_gaussian=3500,
            max_iter_gaussian=7,
            max_iter_network=50,
            num_future_frames=10,
            bool_mask=False,
            bool_wm_predict_velmappc=True,
        )
        self.remote = Mock()

    def run_branch(self, factory, server):
        namespace = dict(self.expected)
        namespace.update(
            self=SimpleNamespace(
                apply_cameras=self.expected["cam_names"],
                _world_model_factory=factory,
            ),
            bool_world_server=server,
            world_server_port=8766,
        )
        # Replace the packaged client and reject the legacy import path.
        with patch.dict(sys.modules, {
            "physmani_bench.world_client": SimpleNamespace(
                WorldModelClient=self.remote),
            "online_evaluation_rlbench.world_client": SimpleNamespace(),
        }):
            exec(self.branch_code, namespace)
        return namespace["world_model"]

    def test_constructor_stores_factory_without_calling_it(self):
        module = sys.modules[RLBenchEnv.__module__]
        factory = Mock()
        environment = Mock()
        with patch.multiple(
            module,
            Environment=environment,
            MoveArmThenGripperFixedSteps=Mock(),
            EndEffectorPoseViaPlanningFixedSteps=Mock(),
            DiscreteZeroStep=Mock(),
        ), patch.object(RLBenchEnv, "create_obs_config"):
            env = RLBenchEnv(
                data_path="unused", world_model_factory=factory)
            default_env = RLBenchEnv(data_path="unused")

        self.assertIs(env._world_model_factory, factory)
        self.assertIsNone(default_env._world_model_factory)
        factory.assert_not_called()
        environment.return_value.launch.assert_not_called()

    def test_local_branch_forwards_arguments_to_factory(self):
        factory = Mock()
        result = self.run_branch(factory, server=False)
        factory.assert_called_once_with(**self.expected)
        self.assertIs(result, factory.return_value)
        self.remote.assert_not_called()

    def test_remote_branch_does_not_require_local_factory(self):
        result = self.run_branch(None, server=True)
        self.remote.assert_called_once_with(
            host="127.0.0.1", port=8766, **self.expected)
        self.assertIs(result, self.remote.return_value)

    def test_missing_local_factory_raises_clear_error(self):
        with self.assertRaisesRegex(ValueError, "world_model_factory"):
            self.run_branch(None, server=False)
        self.remote.assert_not_called()


if __name__ == "__main__":
    unittest.main()