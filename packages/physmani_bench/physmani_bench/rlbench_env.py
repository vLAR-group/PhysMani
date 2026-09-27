"""RLBench environment and rollout execution for PhysMani."""

import glob
import os
from pathlib import Path
from typing import Any, Optional

import einops
import numpy as np
import open3d
import torch
import torch.nn.functional as F
from tqdm import tqdm

from pyrep.const import RenderMode
from pyrep.objects import VisionSensor
from rlbench.backend.exceptions import InvalidActionError
from rlbench.environment import Environment
from rlbench.observation_config import CameraConfig, ObservationConfig
from rlbench.task_environment import TaskEnvironment

from physmani_bench import io_utils
from physmani_bench.logger import BenchmarkLogger
from physmani_bench.collect import ExpertActioner
from physmani_bench.env import (
    DiscreteZeroStep,
    EndEffectorPoseViaPlanningFixedSteps,
    MoveArmThenGripperFixedSteps,
    Mover,
    init_multiple_cameras,
    keypoint_discovery,
    obs_to_attn,
    obs_to_attn_from_sensor,
    task_file_to_task_class,
    transform,
    update_obs,
)
from physmani_bench.runner import (
    update_actioner_kwargs_init_frames,
    update_actioner_kwargs_subsequent_frames,
)

class RLBenchEnv:

    def __init__(
        self,
        data_path,
        image_size=(128, 128),
        apply_rgb=False,
        apply_depth=False,
        apply_pc=False,
        headless=False,
        apply_cameras=("left_shoulder", "right_shoulder", "wrist", "front"),
        fine_sampling_ball_diameter=None,
        collision_checking=False,
        bool_expert_actioner=False,
        world_model_factory=None,
        environment_logger=None,
    ):

        # setup required inputs
        self.data_path = data_path
        self.apply_rgb = apply_rgb
        self.apply_depth = apply_depth
        self.apply_pc = apply_pc
        self.apply_cameras = apply_cameras
        self.apply_mask = True
        self.fine_sampling_ball_diameter = fine_sampling_ball_diameter
        self.image_size = image_size
        # setup RLBench environments
        self.obs_config = self.create_obs_config(
            image_size, apply_rgb, apply_depth, apply_pc, apply_cameras
        )

        self.action_mode = MoveArmThenGripperFixedSteps(
            arm_action_mode=EndEffectorPoseViaPlanningFixedSteps(
                collision_checking=collision_checking,
                add_noise=False,
                bool_log_demo=True),
            gripper_action_mode=DiscreteZeroStep()
        )
        self.env = Environment(
            self.action_mode, str(data_path), self.obs_config,
            headless=headless
        )
        self.image_size = image_size
        self.bool_expert_actioner = bool_expert_actioner
        self._world_model_factory = world_model_factory
        self._environment_logger = environment_logger

    def update_obs(self, obs):
        update_obs(obs, self.apply_cameras, self.cam_list, self.cam_mask_list)
        return

    def get_obs_action(self, obs):
        """
        Fetch the desired state and action based on the provided demo.
            :param obs: incoming obs
            :return: required observation and action list
        """

        # fetch state
        state_dict = {"rgb": [], "depth": [], "pc": [], "mask": []}
        for cam in self.apply_cameras:
            if cam in ['front', 'left_shoulder', 'right_shoulder', 'wrist', 'overhead']:
                if self.apply_rgb:
                    rgb = getattr(obs, "{}_rgb".format(cam))
                    state_dict["rgb"] += [rgb]

                if self.apply_depth:
                    depth = getattr(obs, "{}_depth".format(cam))
                    extrinsics = obs.misc[f"{cam}_camera_extrinsics"]
                    intrinsics = obs.misc[f"{cam}_camera_intrinsics"]
                    near = obs.misc[f"{cam}_camera_near"]
                    far = obs.misc[f"{cam}_camera_far"]
                    depth_m = near + depth * (far - near)
                    state_dict["depth"] += [depth_m[..., None].repeat(3, axis=2)]

                if self.apply_pc:
                    pc = getattr(obs, "{}_point_cloud".format(cam))
                    state_dict["pc"] += [pc]
                
                if self.apply_mask:
                    mask = getattr(obs, "{}_mask".format(cam))
                    state_dict["mask"] += [mask]
            if cam.isdigit():
                idx = [itm.get_name() for itm in self.cam_list].index(cam)
                cam_sensor = self.cam_list[idx]
                if self.apply_rgb:
                    # rgb = cam_sensor.capture_rgb() * 255
                    rgb = getattr(obs, "cam{}_rgb".format(cam))
                    state_dict["rgb"] += [rgb]

                if self.apply_depth:
                    depth = getattr(obs, "cam{}_depth".format(cam))
                    # depth = cam_sensor.capture_depth()
                    extrinsics = cam_sensor.get_matrix()
                    intrinsics = cam_sensor.get_intrinsic_matrix()
                    near = cam_sensor.get_near_clipping_plane()
                    far = cam_sensor.get_far_clipping_plane()
                    depth_m = near + depth * (far - near)
                    state_dict["depth"] += [depth_m[..., None].repeat(3, axis=2)]

                if self.apply_pc:
                    depth = getattr(obs, "cam{}_depth".format(cam))
                    # depth = cam_sensor.capture_depth()
                    extrinsics = cam_sensor.get_matrix()
                    intrinsics = cam_sensor.get_intrinsic_matrix()
                    near = cam_sensor.get_near_clipping_plane()
                    far = cam_sensor.get_far_clipping_plane()
                    depth_m = near + depth * (far - near)
                    pc = VisionSensor.pointcloud_from_depth_and_camera_params(depth_m, extrinsics, intrinsics)
                    state_dict["pc"] += [pc]
                if self.apply_mask:
                    mask = getattr(obs, "cam{}_mask".format(cam))
                    state_dict["mask"] += [mask]

        # fetch action
        action = np.concatenate([obs.gripper_pose, [obs.gripper_open]])
        return state_dict, torch.from_numpy(action).float()

    def get_rgb_pcd_gripper_from_obs(self, obs):
        """
        Return rgb, pcd, and gripper from a given observation
        :param obs: an Observation from the env
        :return: rgb, pcd, gripper
        """
        state_dict, gripper = self.get_obs_action(obs)
        state = transform(state_dict, augmentation=False)
        state = einops.rearrange(
            state,
            "(m n ch) h w -> n m ch h w",
            ch=3,
            n=len(self.apply_cameras),
            m=4
        )
        rgb = state[:, 0].unsqueeze(0)  # 1, N, C, H, W
        depth = state[:, 1].unsqueeze(0)  # 1, N, C, H, W
        depth = depth[:,:,:1]
        pcd = state[:, 2].unsqueeze(0)  # 1, N, C, H, W
        mask = state[:, 3].unsqueeze(0)  # 1, N, C, H, W
        gripper = gripper.unsqueeze(0)  # 1, D

        attns = torch.Tensor([])
        for cam in self.apply_cameras:
            if cam in ['front', 'left_shoulder', 'right_shoulder', 'wrist', 'overhead']:
                u, v = obs_to_attn(obs, cam)
            elif cam.isdigit():
                idx = [itm.get_name() for itm in self.cam_list].index(cam)
                cam_sensor = self.cam_list[idx]
                u, v = obs_to_attn_from_sensor(obs, cam_sensor)
            else:
                raise ValueError(f"Invalid camera name: {cam}")
            attn = torch.zeros(1, 1, 1, self.image_size[0], self.image_size[1])
            if not (u < 0 or u > self.image_size[1] - 1 or v < 0 or v > self.image_size[0] - 1):
                attn[0, 0, 0, v, u] = 1
            attns = torch.cat([attns, attn], 1)
        rgb = torch.cat([rgb, attns], 2)
        return rgb, pcd, depth, gripper, mask

    def get_obs_action_from_demo(self, demo):
        """
        Fetch the desired state and action based on the provided demo.
            :param demo: fetch each demo and save key-point observations
            :param normalise_rgb: normalise rgb to (-1, 1)
            :return: a list of obs and action
        """
        key_frame = keypoint_discovery(demo)
        key_frame.insert(0, 0)
        state_ls = []
        action_ls = []
        for f in key_frame:
            state, action = self.get_obs_action(demo._observations[f])
            state = transform(state, augmentation=False)
            state_ls.append(state.unsqueeze(0))
            action_ls.append(action.unsqueeze(0))
        return state_ls, action_ls

    def get_gripper_matrix_from_action(self, action):
        action = action.cpu().numpy()
        position = action[:3]
        quaternion = action[3:7]
        rotation = open3d.geometry.get_rotation_matrix_from_quaternion(
            np.array((quaternion[3], quaternion[0], quaternion[1], quaternion[2]))
        )
        gripper_matrix = np.eye(4)
        gripper_matrix[:3, :3] = rotation
        gripper_matrix[:3, 3] = position
        return gripper_matrix

    def get_demo(self, task_name, variation, episode_index):
        """
        Fetch a demo from the saved environment.
            :param task_name: fetch task name
            :param variation: fetch variation id
            :param episode_index: fetch episode index: 0 ~ 99
            :return: desired demo
        """
        demos = self.env.get_demos(
            task_name=task_name,
            variation_number=variation,
            amount=1,
            from_episode_number=episode_index,
            random_selection=False
        )
        return demos

    def evaluate_task_on_multiple_variations(
        self,
        task_str: str,
        max_steps: int,
        num_variations: int,  # -1 means all variations
        num_demos: int,
        actioner: Any,
        max_tries: int = 1,
        verbose: bool = False,
        dense_interpolation=False,
        interpolation_length=100,
        num_history=1,
        num_future_frames=10,
        vis_save_dir: str = None,
        bool_future_info: bool = False,
        bool_use_ground_truth_action: bool = False,
        bool_world_server: bool = False,
        world_server_port: int = 8766,
    ):
        # Log environment status through the caller-provided callback.
        if self._environment_logger is not None:
            self._environment_logger(task_str, vis_save_dir)
        self.env.launch()

        camera_resolution = self.image_size
        cam_name_list = [0, 8, 16, 24, 32, 36]
        self.cam_list, self.cam_mask_list = init_multiple_cameras(cam_name_list, camera_resolution)

        task_type = task_file_to_task_class(task_str)
        task = self.env.get_task(task_type)
        task_variations = task.variation_count()

        if num_variations > 0:
            task_variations = np.minimum(num_variations, task_variations)
            task_variations = range(task_variations)
        else:
            task_variations = glob.glob(os.path.join(self.data_path, task_str, "variation*"))
            task_variations = [int(n.split('/')[-1].replace('variation', '')) for n in task_variations]

        var_success_rates = {}
        var_num_valid_demos = {}

        for variation in task_variations:
            task.set_variation(variation)
            success_rate, valid, num_valid_demos = (
                self._evaluate_task_on_one_variation(
                    task_str=task_str,
                    task=task,
                    max_steps=max_steps,
                    variation=variation,
                    num_demos=num_demos // len(task_variations) + 1,
                    actioner=actioner,
                    max_tries=max_tries,
                    verbose=verbose,
                    dense_interpolation=dense_interpolation,
                    interpolation_length=interpolation_length,
                    num_history=num_history,
                    num_future_frames=num_future_frames,
                    vis_save_dir=vis_save_dir,
                    bool_future_info=bool_future_info,
                    bool_use_ground_truth_action=bool_use_ground_truth_action,
                    bool_world_server=bool_world_server,
                    world_server_port=world_server_port,
                )
            )
            if valid:
                var_success_rates[variation] = success_rate
                var_num_valid_demos[variation] = num_valid_demos

        self.env.shutdown()

        var_success_rates["mean"] = (
            sum(var_success_rates.values()) /
            sum(var_num_valid_demos.values())
        )

        return var_success_rates

    def _evaluate_task_on_one_variation(
        self,
        task_str: str,
        task: TaskEnvironment,
        max_steps: int,
        variation: int,
        num_demos: int,
        actioner: Any,
        max_tries: int = 1,
        verbose: bool = False,
        dense_interpolation=False,
        interpolation_length=50,
        num_history=0,
        num_future_frames=10,
        vis_save_dir: Optional[str] = None,
        bool_future_info: bool = False,
        bool_use_ground_truth_action: bool = False,
        bool_world_server: bool = False,
        world_server_port: int = 8766,
    ):
        device = actioner.device

        success_rate = 0
        num_valid_demos = 0
        total_reward = 0
        bool_use_expert_action = isinstance(actioner, ExpertActioner)
        for demo_id in range(num_demos):
            print(f"Starting demo {demo_id}")
            if bool_use_expert_action:
                try:
                    task._task.init_task()
                    descriptions, obs = task.reset()
                except:
                    print(f"Encounter error in reset the environment, will skip this episode.")
                    continue
                self.update_obs(obs)
                num_valid_demos += 1
                real_episode_dir = Path(f'episode{demo_id}')
            else:
                episode_dir = Path(self.data_path) / task_str / f"variation{variation}" / "episodes" / f"episode{demo_id}"
                if not episode_dir.exists():
                    print(f"Episode directory {episode_dir} does not exist, skipping demo {demo_id}")
                    continue
                real_episode_dir = Path(os.readlink(episode_dir))
                demo = self.get_demo(task_str, variation, episode_index=demo_id)[0]
                if task_str == "push_moving_button_high_speed":
                    # handle the case that task._task.var2target_state_list is with len==1
                    var2target_state_list = io_utils.read_pkl(episode_dir / "target_state.pkl")
                    task._task.var2target_state_list = var2target_state_list
                descriptions, _ = task.reset_to_demo(demo)
                num_valid_demos += 1
                if task_str in [
                    "reach_single_moving_target_on_the_table",
                    "reach_single_moving_target_on_the_table_high_speed",
                    "push_moving_button",
                    "push_moving_button_high_speed",
                    "moving_basketball_in_hoop",
                    "moving_basketball_in_hoop_high_speed",
                    'pick_moving_target_on_the_table',
                    'pick_moving_target_on_the_table_high_speed',
                    'put_rubbish_in_moving_bin',
                    'put_rubbish_in_moving_bin_high_speed',
                ]:
                    var2target_state_list = io_utils.read_pkl(episode_dir / "target_state.pkl")
                    task._task.var2target_state_list = var2target_state_list
                    task._task.init_episode(variation)
                elif task_str in [
                    "place_cups_on_rotating_frame",
                    "place_cups_on_rotating_frame_high_speed",
                    "remove_cups_from_rotating_frame",
                    "remove_cups_from_rotating_frame_high_speed",
                    "beat_the_rotating_buzz",
                    "beat_the_rotating_buzz_high_speed",
                    "close_moving_box",
                    ]:
                    var2target_state_list = io_utils.read_pkl(episode_dir / "target_state.pkl")
                    target_state = var2target_state_list[variation]
                    task._task.target_state_list = [{
                        "yaw_speed": target_state["yaw_speed"],
                        "t0": 0,
                    }]
                    task._task.var2target_state_list = var2target_state_list
                    task._task.init_episode(variation)
                elif task_str in [
                    "insert_onto_rotating_peg",
                    "insert_onto_rotating_peg_high_speed",
                ]:
                    var2target_state_list = io_utils.read_pkl(episode_dir / "target_state.pkl")
                    target_state = var2target_state_list[variation]
                    task._task.target_state_list = [{
                        "yaw_speed": target_state["yaw_speed"],
                        "t0": 0,
                    }]
                    task._task.var2target_state_list = var2target_state_list
                    task._task.init_episode(variation, bool_random_place=False)
                else:
                    raise NotImplementedError
                task._scene.pyrep.step()
                obs = task.get_observation()
                self.update_obs(obs)
                task._task.disable_expert_plan()
                actioner.load_episode(task_str, variation) 
            reward = 0.0
            max_reward = 0.0
            rgbs = torch.Tensor([]).to(device)
            pcds = torch.Tensor([]).to(device)
            grippers = torch.Tensor([]).to(device)
            move = Mover(task, self)
            logger = BenchmarkLogger(
                log_dir=Path(vis_save_dir)/task_str/f"variation{variation}"/real_episode_dir.name,
                bool_enable=bool_use_expert_action,
            )
            if (Path(vis_save_dir)/task_str/f"variation{variation}"/real_episode_dir.name/'metric_dict.json').exists():
                print(f"Metric dict file already exists, will skip this episode.")
                continue
            if bool_future_info:
                dt = 0.05
                num_future_downsample_factor = 10
                num_future_obs = int(np.round(num_future_frames / num_future_downsample_factor))
                max_iter_network = 50
                max_iter_gaussian = 7
                num_init_gaussian = 25000
                max_iter_cano_gaussian = 3500
                # common_utils.fix_random_seed(seed=123)
                # device = torch.device("cuda:0")
                episode_dir = Path(self.data_path) / task_str / f"variation{variation}" / "episodes" / f"episode{demo_id}"
                bool_wm_predict_velmappc = False
                if actioner._policy.__class__.__name__ in [
                    'ForesightDiffuserActorV4',
                    'ForesightDiffuserActorV5',
                    'ForesightDiffuserActorV6']:
                    bool_wm_predict_velmappc = True
                elif actioner._policy.__class__.__name__ == 'PolicyClient' and \
                    actioner._policy._model_name in [
                        'foresight_diffuser_actor_v4',
                        'foresight_diffuser_actor_v5',
                        'foresight_diffuser_actor_v6',
                    ]:
                    bool_wm_predict_velmappc = True
                if bool_world_server:
                    from physmani_bench.world_client import WorldModelClient
                    world_model = WorldModelClient(
                        host="127.0.0.1",
                        port=world_server_port,
                        logger=logger,
                        device=device,
                        episode_dir=episode_dir,
                        cam_names=self.apply_cameras,
                        num_init_gaussian=num_init_gaussian,
                        max_iter_cano_gaussian=max_iter_cano_gaussian,
                        max_iter_gaussian=max_iter_gaussian,
                        max_iter_network=max_iter_network,
                        num_future_frames=num_future_frames,
                        bool_mask=False,
                        bool_wm_predict_velmappc=bool_wm_predict_velmappc,
                    )
                else:
                    if self._world_model_factory is None:
                        raise ValueError(
                            "Local world-model execution requires "
                            "world_model_factory."
                        )
                    world_model = self._world_model_factory(
                        logger=logger,
                        device=device,
                        episode_dir=episode_dir,
                        cam_names=self.apply_cameras,
                        num_init_gaussian=num_init_gaussian,
                        max_iter_cano_gaussian=max_iter_cano_gaussian,
                        max_iter_gaussian=max_iter_gaussian,
                        max_iter_network=max_iter_network,
                        num_future_frames=num_future_frames,
                        bool_mask=False,
                        bool_wm_predict_velmappc=bool_wm_predict_velmappc,
                    )
                world_model.last_t = 0
                world_model.cur_t = 0
                rgb, pcd, depth, gripper, mask = self.get_rgb_pcd_gripper_from_obs(obs)
                world_model.init(
                    rgb[:, :, :3, ...],
                    pcd,
                    depth,
                    gripper=gripper,
                    mask=mask,
                )
                def scene_call_back_func_wrapper(rlbench_env, world_model):
                    def scene_call_back_func():
                        if world_model is not None:
                            obs_ = task._scene.get_observation()
                            rlbench_env.update_obs(obs_)
                            rgb_, pcd_, depth_, gripper_, _ = rlbench_env.get_rgb_pcd_gripper_from_obs(obs_)
                            world_model.cur_t = world_model.cur_t + dt
                            # try:
                            world_model.update(
                                rgb=rgb_[:, :, :3],
                                pcd=pcd_,
                                last_t=world_model.last_t,
                                cur_t=world_model.cur_t,
                                depth=depth_,
                                mask=None,
                                gripper=gripper_[0].clone(),
                            )
                            # except:
                            #     reward = 0
                            #     terminate = 1
                            #     break
                            world_model.last_t = world_model.cur_t
                            return
                    return scene_call_back_func
                task._scene.register_step_callback(
                    scene_call_back_func_wrapper(self, world_model)
                )
            else:
                world_model = None
            for step_id in range(max_steps):
                rgb, pcd, depth, gripper, _ = self.get_rgb_pcd_gripper_from_obs(obs)
                if world_model is not None:
                    if step_id == 0:
                        actioner_kwargs = update_actioner_kwargs_init_frames(
                            rgb,
                            pcd,
                            gripper,
                            num_future_obs,
                            num_future_downsample_factor,
                            bool_wm_predict_velmappc = bool_wm_predict_velmappc,
                        )
                    else:
                        assert (world_model.cur_t - world_model._model.network_t.item()) < 1e-5
                        try:
                            wm_output = world_model.predict(
                                num_future_frames=num_future_frames,
                                dt=dt,
                            )
                        except:
                            print(f"Encounter error in world_model.predict at step {step_id}, will terminate this episode.")
                            terminate = True
                            break
                        actioner_kwargs = update_actioner_kwargs_subsequent_frames(
                            wm_output,
                            world_model,
                            num_future_downsample_factor,
                            dt=dt,
                            num_future_obs=num_future_obs,
                            bool_wm_predict_velmappc = bool_wm_predict_velmappc,
                        )
                    if 'next_gripper' in actioner_kwargs:
                        if actioner._policy.__class__.__name__ == 'PolicyClient':
                            if actioner._policy._model_name != 'foresight_diffuser_actor_v3':
                                actioner_kwargs.pop('next_gripper')
                        elif actioner._policy.__class__.__name__ != 'ForesightDiffuserActorV3':
                            actioner_kwargs.pop('next_gripper')
                else:
                    actioner_kwargs = {}
                for k, v in actioner_kwargs.items():
                    actioner_kwargs[k] = v.to(device)
                rgb = rgb.to(device)
                pcd = pcd.to(device)
                gripper = gripper.to(device)

                rgbs = torch.cat([rgbs, rgb.unsqueeze(1)], dim=1)
                pcds = torch.cat([pcds, pcd.unsqueeze(1)], dim=1)
                grippers = torch.cat([grippers, gripper.unsqueeze(1)], dim=1)

                # Prepare proprioception history
                rgbs_input = rgbs[:, -1:][:, :, :, :3]
                pcds_input = pcds[:, -1:]
                pcds_input[:,:,:,0] = torch.clamp(pcds_input[:,:,:,0], -2.5, 2.5)
                pcds_input[:,:,:,1] = torch.clamp(pcds_input[:,:,:,1], -2.5, 2.5)
                pcds_input[:,:,:,2] = torch.clamp(pcds_input[:,:,:,2], 0, 2)
                if num_history < 1:
                    gripper_input = grippers[:, -1]
                else:
                    gripper_input = grippers[:, -num_history:]
                    npad = num_history - gripper_input.shape[1]
                    gripper_input = F.pad(
                        gripper_input, (0, 0, npad, 0), mode='replicate'
                    )
                try:
                    if bool_use_expert_action:
                        output = actioner.predict(
                            task,
                            interpolation_length=interpolation_length,
                            step_id=step_id,
                            save_dir=Path(f'{vis_save_dir}/eval_sim/{task_str}_var{variation}_epi{demo_id}'),
                            real_episode_dir=real_episode_dir,
                            logger=logger,
                        )
                    else:
                        output = actioner.predict(
                            rgbs_input,
                            pcds_input,
                            gripper_input,
                            interpolation_length=interpolation_length,
                            step_id=step_id,
                            save_dir=Path(f'{vis_save_dir}/eval_sim/{task_str}_var{variation}_epi{demo_id}'),
                            real_episode_dir=real_episode_dir,
                            logger=logger,
                            **actioner_kwargs,
                        )
                except:
                    print(f"Encounter error in actioner.predict at step {step_id}, will terminate this episode.")
                    terminate = True
                    break
                print(f"Step {step_id}")
                # Update the observation based on the predicted action
                # Execute entire predicted trajectory step by step
                trajectory = output["trajectory"][-1].cpu().numpy()
                trajectory[:, -1] = trajectory[:, -1].round()
                # execute
                for action in tqdm(trajectory):
                    if bool_use_ground_truth_action:
                        idx_demo = int(step_id * 10)
                        expert_dir = Path(real_episode_dir) / "expert_info"
                        expert_pkl = expert_dir / f"{idx_demo}.pkl"
                        if expert_pkl.exists():
                            expert_info = io_utils.read_pkl(expert_pkl)
                        else:
                            # fallback: use the last pkl under expert_info/
                            pkls = sorted(expert_dir.glob("*.pkl"))
                            if len(pkls) == 0:
                                raise FileNotFoundError(f"No *.pkl found under {expert_dir}")
                            # prefer numeric filename ordering when possible
                            def _pkl_key(p: Path):
                                s = p.stem
                                return int(s) if s.isdigit() else s
                            last_pkl = sorted(pkls, key=_pkl_key)[-1]
                            expert_info = io_utils.read_pkl(last_pkl)
                        action = expert_info['trajectory'].reshape(-1)
                    task._task.logger = logger
                    task._task.variation = variation
                    task._task.real_episode_dir = real_episode_dir.name
                    task._task.cam_names = self.apply_cameras
                    task._task.camera_list = self.cam_list
                    task._task.camera_mask_list = self.cam_mask_list
                    task._task.descriptions = descriptions
                    try:
                        obs, reward, terminate, _ = move(action)
                    except InvalidActionError:
                        print(f"Encounter invalid action error at step {step_id}, will terminate this episode.")
                        terminate = True
                        break
                    self.update_obs(obs)
                    if reward == 1:
                        break
                # Update the observation based on the predicted action
                max_reward = max(max_reward, reward)

                if reward == 1:
                    success_rate += 1
                    if logger.bool_enable:
                        logger.log_demo(
                            obs=task._scene.get_observation(),
                            scene=task._scene,
                            task=task._task,
                            action=action,
                        )
                    break

                if terminate:
                    print("The episode has terminated!")
                    break


            total_reward += max_reward
            if reward == 0:
                step_id += 1

            print(
                task_str,
                "Variation",
                variation,
                "Demo",
                demo_id,
                "Reward",
                f"{reward:.2f}",
                "max_reward",
                f"{max_reward:.2f}",
                f"SR: {success_rate}/{demo_id+1}",
                f"SR: {total_reward:.2f}/{demo_id+1}",
                "# valid demos", num_valid_demos,
            )
            logger.log(f"{task_str}_variation{variation}_epi{demo_id}_reward", reward)
            logger.save()

        # Compensate for failed demos
        if num_valid_demos == 0:
            assert success_rate == 0
            valid = False
        else:
            valid = True

        return success_rate, valid, num_valid_demos

    def create_obs_config(
        self, image_size, apply_rgb, apply_depth, apply_pc, apply_cameras, **kwargs
    ):
        """
        Set up observation config for RLBench environment.
            :param image_size: Image size.
            :param apply_rgb: Applying RGB as inputs.
            :param apply_depth: Applying Depth as inputs.
            :param apply_pc: Applying Point Cloud as inputs.
            :param apply_cameras: Desired cameras.
            :return: observation config
        """
        unused_cams = CameraConfig()
        unused_cams.set_all(False)
        used_cams = CameraConfig(
            rgb=apply_rgb,
            point_cloud=apply_pc,
            depth=apply_depth,
            mask=True,
            image_size=image_size,
            render_mode=RenderMode.OPENGL,
            depth_in_meters=False,
            **kwargs,
        )

        camera_names = apply_cameras
        kwargs = {}
        for n in camera_names:
            kwargs[n] = used_cams

        obs_config = ObservationConfig(
            front_camera=kwargs.get("front", unused_cams),
            left_shoulder_camera=kwargs.get("left_shoulder", unused_cams),
            right_shoulder_camera=kwargs.get("right_shoulder", unused_cams),
            wrist_camera=kwargs.get("wrist", unused_cams),
            overhead_camera=kwargs.get("overhead", unused_cams),
            joint_forces=False,
            joint_positions=True,
            joint_velocities=True,
            task_low_dim_state=False,
            gripper_touch_forces=False,
            gripper_pose=True,
            gripper_open=True,
            gripper_matrix=True,
            gripper_joint_positions=True,
        )

        return obs_config