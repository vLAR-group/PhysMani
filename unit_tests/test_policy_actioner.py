"""Preserve remote policy observation and action preparation."""

import unittest
from unittest.mock import Mock, patch

import torch

from physmani_bench.policy_client import PolicyClient
from physmani_policy.actioner import Actioner


class PolicyActionerTest(unittest.TestCase):
    def setUp(self):
        self.transport = Mock()
        self.transport.infer.return_value = {"status": "success"}

        with patch(
            "physmani_bench.policy_client.WebsocketClientPolicy",
            return_value=self.transport,
        ):
            self.policy = PolicyClient(device="cpu")

        self.transport.infer.reset_mock()
        self.instruction = torch.arange(
            6, dtype=torch.float32
        ).reshape(2, 3)
        self.actioner = Actioner(
            policy=self.policy,
            instructions={
                "task_a": {2: self.instruction.unsqueeze(0)}
            },
            apply_cameras=("front",),
            action_dim=8,
            predict_trajectory=True,
        )

    def test_load_episode_selects_instruction_and_resets_actions(self):
        self.actioner._actions = {"stale": "action"}

        self.actioner.load_episode("task_a", 2)

        self.assertEqual(self.actioner._task_str, "task_a")
        self.assertEqual(self.actioner._actions, {})
        self.assertTrue(
            torch.equal(
                self.actioner._instr,
                self.instruction.unsqueeze(0),
            )
        )
        self.transport.infer.assert_not_called()

        # Preserve the existing remote-device behavior.
        self.assertEqual(self.policy.device, torch.device("cpu"))
        self.assertEqual(
            self.actioner.device,
            torch.device("cuda:0"),
        )

    def test_remote_trajectory_preserves_preprocessing_and_output(self):
        self.actioner.load_episode("task_a", 2)

        rgbs = torch.linspace(-1, 1, 24).reshape(
            1, 2, 1, 3, 2, 2
        )
        pcds = torch.arange(
            24, dtype=torch.float32
        ).reshape(1, 2, 1, 3, 2, 2)
        gripper = torch.arange(
            16, dtype=torch.float32
        ).reshape(1, 2, 8)
        next_rgbs = torch.tensor([-1.0, 0.0, 1.0])
        original_rgbs = rgbs.clone()
        original_next_rgbs = next_rgbs.clone()
        trajectory = torch.ones(1, 3, 8)

        def infer(payload):
            self.assertFalse(torch.is_grad_enabled())
            return {"action": trajectory}

        self.transport.infer.side_effect = infer

        result = self.actioner.predict(
            rgbs,
            pcds,
            gripper,
            interpolation_length=4,
            next_rgb_obs=next_rgbs,
        )

        self.transport.infer.assert_called_once()
        payload = self.transport.infer.call_args.args[0]
        self.assertEqual(
            set(payload),
            {
                "fake_traj",
                "traj_mask",
                "rgbs",
                "pcds",
                "instr",
                "gripper",
                "run_inference",
                "next_rgb_obs",
            },
        )
        self.assertTrue(
            torch.equal(
                payload["fake_traj"],
                torch.zeros(1, 3, 8, dtype=torch.int64),
            )
        )
        self.assertEqual(payload["fake_traj"].dtype, torch.int64)
        self.assertTrue(
            torch.equal(
                payload["traj_mask"],
                torch.zeros(1, 3, dtype=torch.bool),
            )
        )
        self.assertEqual(payload["traj_mask"].dtype, torch.bool)
        self.assertTrue(
            torch.equal(payload["rgbs"], rgbs[:, -1] / 2 + 0.5)
        )
        self.assertTrue(
            torch.equal(payload["pcds"], pcds[:, -1])
        )
        self.assertTrue(
            torch.equal(
                payload["instr"],
                self.instruction.unsqueeze(0),
            )
        )
        self.assertTrue(
            torch.equal(payload["gripper"], gripper[..., :7])
        )
        self.assertIs(payload["run_inference"], True)
        self.assertTrue(
            torch.equal(
                payload["next_rgb_obs"],
                torch.tensor([0.0, 0.5, 1.0]),
            )
        )

        self.assertEqual(set(result), {"action", "trajectory"})
        self.assertIsNone(result["action"])
        self.assertIs(result["trajectory"], trajectory)
        self.assertTrue(torch.equal(rgbs, original_rgbs))
        self.assertTrue(torch.equal(next_rgbs, original_next_rgbs))

    def test_prediction_without_instruction_does_not_send_request(self):
        rgbs = torch.zeros(1, 2, 1, 3, 2, 2)
        pcds = torch.zeros_like(rgbs)
        gripper = torch.zeros(1, 2, 8)

        with self.assertRaises(ValueError):
            self.actioner.predict(
                rgbs,
                pcds,
                gripper,
                interpolation_length=4,
            )

        self.transport.infer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
