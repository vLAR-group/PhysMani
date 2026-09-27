"""Policy action preparation for online evaluation."""

import random

import numpy as np
import torch

from physmani_bench.env import keypoint_discovery


class Actioner:

    def __init__(
        self,
        policy=None,
        instructions=None,
        apply_cameras=("left_shoulder", "right_shoulder", "wrist"),
        action_dim=7,
        predict_trajectory=True
    ):
        self._policy = policy
        self._instructions = instructions
        self._apply_cameras = apply_cameras
        self._action_dim = action_dim
        self._predict_trajectory = predict_trajectory

        self._actions = {}
        self._instr = None
        self._task_str = None

        self._policy.eval()

    def load_episode(self, task_str, variation):
        self._task_str = task_str
        instructions = list(self._instructions[task_str][variation])
        self._instr = random.choice(instructions).unsqueeze(0)
        # self._task_id = torch.tensor(TASK_TO_ID[task_str]).unsqueeze(0)
        self._actions = {}

    def get_action_from_demo(self, demo):
        """
        Fetch the desired state and action based on the provided demo.
            :param demo: fetch each demo and save key-point observations
            :return: a list of obs and action
        """
        key_frame = keypoint_discovery(demo)

        action_ls = []
        trajectory_ls = []
        for i in range(len(key_frame)):
            obs = demo[key_frame[i]]
            action_np = np.concatenate([obs.gripper_pose, [obs.gripper_open]])
            action = torch.from_numpy(action_np)
            action_ls.append(action.unsqueeze(0))

            trajectory_np = []
            for j in range(key_frame[i - 1] if i > 0 else 0, key_frame[i]):
                obs = demo[j]
                trajectory_np.append(np.concatenate([
                    obs.gripper_pose, [obs.gripper_open]
                ]))
            trajectory_ls.append(np.stack(trajectory_np))

        trajectory_mask_ls = [
            torch.zeros(1, key_frame[i] - (key_frame[i - 1] if i > 0 else 0)).bool()
            for i in range(len(key_frame))
        ]

        return action_ls, trajectory_ls, trajectory_mask_ls

    @torch.no_grad()
    def predict(self, rgbs, pcds, gripper,
                interpolation_length=None, step_id=None, save_dir=None, real_episode_dir=None, logger=None, **kwargs):
        """
        Args:
            rgbs: (bs, num_hist, num_cameras, 3, H, W)
            pcds: (bs, num_hist, num_cameras, 3, H, W)
            gripper: (B, nhist, output_dim)
            interpolation_length: an integer

        Returns:
            {"action": torch.Tensor, "trajectory": torch.Tensor}
        """
        output = {"action": None, "trajectory": None}

        rgbs = rgbs / 2 + 0.5  # in [0, 1]
        if 'next_rgb_obs' in kwargs:
            kwargs['next_rgb_obs'] = kwargs['next_rgb_obs'] / 2 + 0.5  # in [0, 1]

        if self._instr is None:
            raise ValueError()

        self._instr = self._instr.to(rgbs.device)
        # self._task_id = self._task_id.to(rgbs.device)

        # Predict trajectory
        if self._predict_trajectory:
            print('Predict Trajectory')
            fake_traj = torch.full(
                [1, interpolation_length - 1, gripper.shape[-1]], 0
            ).to(rgbs.device)
            traj_mask = torch.full(
                [1, interpolation_length - 1], False
            ).to(rgbs.device)
            if self._policy.__class__.__name__ == "PolicyClient":
                is_act3d = False
            else:
                from physmani_policy.models.act3d import Act3D

                is_act3d = isinstance(self._policy, Act3D)

            if is_act3d:
                output_dict = self._policy(
                    rgbs[:, -1],
                    pcds[:, -1],
                    self._instr,
                    gripper[..., 0, :7],
                    **kwargs,
                )
                output["trajectory"] = self._policy.prepare_action(output_dict)
                output["trajectory"] = output["trajectory"].unsqueeze(1)
            else:
                output_dict = self._policy(
                    fake_traj,
                    traj_mask,
                    rgbs[:, -1],
                    pcds[:, -1],
                    self._instr,
                    gripper[..., :7],
                    run_inference=True,
                    **kwargs,
                )
                output["trajectory"] = output_dict['action']
            if logger is not None:
                pass
                # logger.log_evaluation_simulation_model_forward(
                #     input_dict=dict(
                #         gt_trajectory=fake_traj,
                #         trajectory_mask=traj_mask,
                #         rgb_obs=rgbs[:, -1],
                #         pcd_obs=pcds[:, -1],
                #         instruction=self._instr,
                #         curr_gripper=gripper[..., :7],
                #         **kwargs,
                #     ),
                #     output_dict=dict(
                #         out=output_dict,
                #     ),
                #     step_id=step_id
                # )
        else:
            print('Predict Keypose')
            pred = self._policy(
                rgbs[:, -1],
                pcds[:, -1],
                self._instr,
                gripper[:, -1, :self._action_dim],
            )
            # Hackish, assume self._policy is an instance of Act3D
            output["action"] = self._policy.prepare_action(pred)

        return output

    @property
    def device(self):
        if self._policy.__class__.__name__ != 'PolicyClient':
            return next(self._policy.parameters()).device
        else:
            return torch.device('cuda:0')
