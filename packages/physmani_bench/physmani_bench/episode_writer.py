import os
import pickle
from pathlib import Path
from typing import Tuple

import numpy as np
from PIL import Image
from rlbench.backend import utils
from rlbench.backend.const import (
    DEPTH_SCALE,
    FRONT_DEPTH_FOLDER,
    FRONT_MASK_FOLDER,
    FRONT_RGB_FOLDER,
    IMAGE_FORMAT,
    LOW_DIM_PICKLE,
)

from physmani_bench.episode_types import LowDimObservation
from physmani_bench.io_utils import write_pkl

def check_and_make(dir):
    if not os.path.exists(dir):
        os.makedirs(dir)

def save_observations(
    obs,
    save_dir,
    frame_id,
    camera_names,
    camera_list,
    camera_mask_list,
    ):
    def _get_camera(target_cam_name: str) -> Tuple:
        idx = [itm.get_name() for itm in camera_list].index(target_cam_name)
        cam_sensor = camera_list[idx]
        cam_mask_sensor = camera_mask_list[idx]
        return cam_sensor, cam_mask_sensor

    # save fixed cameras
    # save nerf cameras (maybe you need to update)
    example_path = Path(save_dir)
    front_rgb_path = os.path.join(example_path, FRONT_RGB_FOLDER)
    front_depth_path = os.path.join(example_path, FRONT_DEPTH_FOLDER)
    front_mask_path = os.path.join(example_path, FRONT_MASK_FOLDER)
    check_and_make(front_rgb_path)
    check_and_make(front_depth_path)
    check_and_make(front_mask_path)

    front_rgb = Image.fromarray(obs.front_rgb)
    front_depth = utils.float_array_to_rgb_image(obs.front_depth, scale_factor=DEPTH_SCALE)
    front_mask = Image.fromarray((obs.front_mask * 255).astype(np.uint8))
    front_rgb.save(os.path.join(front_rgb_path, IMAGE_FORMAT % frame_id))
    front_depth.save(os.path.join(front_depth_path, IMAGE_FORMAT % frame_id))
    front_mask.save(os.path.join(front_mask_path, IMAGE_FORMAT % frame_id))

    # 采集 nerf camera rgb, pcd, depth, camera pose, mask
    for cam_name in camera_names:
        if not cam_name.isdigit():
            continue
        nerf_rgb_path = os.path.join(example_path, f"nerf_data/{frame_id}/images/")
        nerf_depth_path = os.path.join(example_path, f"nerf_data/{frame_id}/depths/")
        nerf_mask_path = os.path.join(example_path, f"nerf_data/{frame_id}/masks/")
        nerf_pose_path = os.path.join(example_path, f"nerf_data/{frame_id}/poses/")
        check_and_make(nerf_rgb_path)
        check_and_make(nerf_depth_path)
        check_and_make(nerf_mask_path)
        check_and_make(nerf_pose_path)
        nerf_rgb = Image.fromarray(getattr(obs, f"cam{cam_name}_rgb").astype(np.uint8))
        nerf_depth = utils.float_array_to_rgb_image(getattr(obs, f"cam{cam_name}_depth"), scale_factor=DEPTH_SCALE)
        nerf_mask = Image.fromarray((getattr(obs, f"cam{cam_name}_mask") * 255).astype(np.uint8))
        cam, _ = _get_camera(cam_name)
        extrinsic = cam.get_matrix()
        intrinsic = cam.get_intrinsic_matrix()
        near, far = cam.get_near_clipping_plane(), cam.get_far_clipping_plane()
        nerf_rgb.save(os.path.join(nerf_rgb_path, f"{cam_name}.png"))
        nerf_depth.save(os.path.join(nerf_depth_path, f"{cam_name}.png"))
        nerf_mask.save(os.path.join(nerf_mask_path, f"{cam_name}.png"))
        write_pkl({
            "intrinsic": intrinsic,
            "extrinsic": extrinsic,
            "near": near,
            "far": far,
        }, os.path.join(nerf_pose_path, f"{cam_name}.pkl"))
    return

def save_expert_info(expert_info_dict, save_dir, frame_id):
    example_path = Path(save_dir)
    expert_info_path = example_path/ "expert_info"
    check_and_make(expert_info_path)
    write_pkl(expert_info_dict, expert_info_path / f"{frame_id}.pkl")
    return

def save_low_dim_obs(obs, save_dir, low_dim_obs_demo):
    # 采集 low_dim_observation
    obs.misc['gripper_joint_positions'] = obs.gripper_joint_positions
    low_dim_obs = LowDimObservation(
        gripper_pose=obs.gripper_pose,
        gripper_open=obs.gripper_open,
        joint_positions=obs.joint_positions,
        misc=obs.misc,
    )
    low_dim_obs_demo._observations.append(low_dim_obs)
    with open(os.path.join(save_dir, LOW_DIM_PICKLE), 'wb') as f:
        pickle.dump(low_dim_obs_demo, f)
    return low_dim_obs_demo

def save_variation_number(variation_number, save_dir):
    with open(os.path.join(save_dir, "variation_number.pkl"), 'wb') as f:
        pickle.dump(int(variation_number), f)
    return

def save_variation_description(description, save_dir):
    with open(os.path.join(save_dir, "variation_descriptions.pkl"), 'wb') as f:
        pickle.dump(description, f)
    return

def save_target_state(target_state_list, save_dir):
    with open(os.path.join(save_dir, "target_state.pkl"), 'wb') as f:
        pickle.dump(target_state_list, f)
    return