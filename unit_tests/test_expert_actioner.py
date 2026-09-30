"""Tests for expert execution and shared entrypoint initialization."""

import ast
import importlib
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from physmani_policy import evaluate as evaluate_policy
from physmani_bench.collect import ExpertActioner


class ExpertActionerTest(unittest.TestCase):


    def test_expert_predict_without_policy(self):
        expert = ExpertActioner(action_dim=8, device="cpu")
        self.assertIsNone(expert._policy)
        self.assertEqual(expert.device, torch.device("cpu"))
        task = SimpleNamespace(stage=0)
        trajectory = torch.zeros(1, 2, 8)

        def dispatch(received_task):
            self.assertIs(received_task, task)
            self.assertFalse(torch.is_grad_enabled())
            return {"trajectory": trajectory, "stage": 3}

        module = importlib.import_module(ExpertActioner.__module__)
        with patch.object(module, "get_expert_info", side_effect=dispatch):
            result = expert.predict(SimpleNamespace(_task=task))

        self.assertIs(result["trajectory"], trajectory)
        self.assertEqual(result["stage"], 3)
        self.assertEqual(task.stage, 3)

    def test_supplied_policy_keeps_existing_behavior(self):
        policy = Mock()
        parameter = torch.nn.Parameter(torch.zeros(1))
        policy.parameters.side_effect = lambda: iter([parameter])
        expert = ExpertActioner(policy=policy, device="cuda")
        policy.eval.assert_called_once_with()
        self.assertEqual(expert.device, parameter.device)

        client = type("PolicyClient", (), {})()
        client.eval = Mock()
        expert = ExpertActioner(policy=client, device="cpu")
        client.eval.assert_called_once_with()
        self.assertEqual(expert.device, torch.device("cuda:0"))

    def test_shared_entrypoint_initializes_each_mode(self):
        filename = evaluate_policy.__file__
        tree = ast.parse(Path(filename).read_text())
        main = next(
            node for node in tree.body
            if isinstance(node, ast.If)
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
            and node.test.left.id == "__name__"
        )
        code = compile(
            ast.Module(body=main.body, type_ignores=[]), filename, "exec"
        )

        for expert_mode, server_mode in ((1, 0), (1, 1), (0, 0), (0, 1)):
            with self.subTest(expert=expert_mode, server=server_mode):
                args = SimpleNamespace(
                    bool_expert_actioner=expert_mode,
                    bool_policy_server=server_mode,
                    cameras=("front,8,16,36",),
                    output_file="unused/results.json",
                    seed=0,
                    data_dir="unused",
                    image_size="256,256",
                    headless=1,
                    collision_checking=0,
                    instructions="unused.pkl",
                    action_dim=8,
                    predict_trajectory=1,
                    device="cpu",
                    tasks=(),
                )
                parser = Mock()
                parser.return_value.parse_args.return_value = args
                load_models = Mock()
                create_client = Mock()
                environment = Mock()
                policy_actioner = Mock()
                namespace = dict(vars(evaluate_policy))
                namespace.update(
                    Arguments=parser,
                    load_models=load_models,
                    create_policy_client=create_client,
                    RLBenchEnv=environment,
                    Actioner=policy_actioner,
                    ExpertActioner=ExpertActioner,
                    load_instructions=Mock(return_value={}),
                    load_episodes=Mock(
                        return_value={"max_episode_length": {}}
                    ),
                    os=SimpleNamespace(
                        makedirs=Mock(),
                        path=evaluate_policy.os.path,
                        environ={
                            "PHYSMANI_PROJECT_ROOT": str(
                                Path(__file__).resolve().parents[1]
                            ),
                        },
                    ),
                    torch=Mock(),
                    np=Mock(),
                    random=Mock(),
                    print=Mock(),
                )
                exec(code, namespace)
                environment.assert_called_once()
                self.assertIs(
                    environment.call_args.kwargs["world_model_factory"],
                    evaluate_policy.WorldModel,
                )
                self.assertIs(
                    environment.call_args.kwargs["environment_logger"].func,
                    evaluate_policy.log_environment_status,
                )
                self.assertEqual(
                    environment.call_args.kwargs["environment_logger"].keywords,
                    {"repo_root": Path(__file__).resolve().parents[1]},
                )
                self.assertEqual(args.cameras, ("front", "8", "16", "36"))
                environment.return_value.evaluate_task_on_multiple_variations.assert_not_called()

                if expert_mode:
                    load_models.assert_not_called()
                    create_client.assert_not_called()
                    policy_actioner.assert_not_called()
                    self.assertIsInstance(namespace["actioner"], ExpertActioner)
                    self.assertIsNone(namespace["actioner"]._policy)
                    self.assertEqual(
                        namespace["actioner"].device, torch.device("cpu")
                    )
                else:
                    selected = create_client if server_mode else load_models
                    unused = load_models if server_mode else create_client
                    selected.assert_called_once_with(args)
                    unused.assert_not_called()
                    policy_actioner.assert_called_once_with(
                        policy=selected.return_value,
                        instructions={},
                        apply_cameras=("front", "8", "16", "36"),
                        action_dim=8,
                        predict_trajectory=True,
                    )


if __name__ == "__main__":
    unittest.main()
