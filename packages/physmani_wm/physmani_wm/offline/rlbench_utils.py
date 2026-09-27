import math
import torch
import numpy as np
from typing import Dict, Tuple
from pyrep.objects import VisionSensor
from rlbench.backend.utils import image_to_float_array
from rlbench.backend.const import DEPTH_SCALE
from scipy.spatial.transform import Rotation
from physmani_bench import io_utils
from physmani_wm import gs_utils
from physmani_bench.io_utils import read_pkl

def get_eepose_openness_and_joints(
    low_dim_obs_path: str,
    frame_id: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    data = read_pkl(low_dim_obs_path)
    gripper_pose = data._observations[frame_id].gripper_pose
    gripper_pose[3:] = gs_utils.normalize_quaternion_np(gripper_pose[3:])
    gripper_open = data._observations[frame_id].gripper_open
    joints = data._observations[frame_id].joint_positions
    return (
        gripper_pose,
        np.array([gripper_open]),
        joints,
    )

def get_cam_param(low_dim_obs_path: str, cam_name: str, frame_id: int = 0) -> Dict:
    data = read_pkl(low_dim_obs_path)
    misc_dict = data._observations[frame_id].misc
    return {
        "intrinsics": misc_dict[f'{cam_name}_camera_intrinsics'],
        "extrinsics": misc_dict[f'{cam_name}_camera_extrinsics'], 
        "cam_name": cam_name,
        "near": misc_dict[f'{cam_name}_camera_near'],
        "far": misc_dict[f'{cam_name}_camera_far'],
    }

def get_cam_param_from_txt(pose_path: str) -> Dict:
    with open(pose_path, 'r') as file:
        lines = file.readlines()
    
    # Process the extrinsics (first 4 lines)
    extrinsics = []
    for i in range(4):
        extrinsics.append([float(value) for value in lines[i].strip().split()])
    
    # Process the intrinsics (next 3 lines)
    intrinsics = []
    for i in range(5, 8):
        intrinsics.append([float(value) for value in lines[i].strip().split()])
    return {
        'extrinsics': np.array(extrinsics),
        'intrinsics': np.array(intrinsics),
        'near': 0.01,
        'far': 10.0,
    }

def read_depth(path: str, cam_param_dict: Dict, bool_metric: bool=False) -> np.ndarray:
    depth = image_to_float_array(io_utils.read_image(path), DEPTH_SCALE)
    if bool_metric:
        near = cam_param_dict['near']
        far = cam_param_dict['far']
        depth = near + depth * (far - near)
    return depth

def convert_depth_to_point_cloud(
        depth_m: np.ndarray,
        cam_param_dict: Dict) -> np.ndarray:
    return VisionSensor.pointcloud_from_depth_and_camera_params(
        depth_m,
        cam_param_dict['extrinsics'],
        cam_param_dict['intrinsics'],
    )

def extrinsic_rlbench_to_colmap(extrinsics):
    R = extrinsics[:3, :3]
    t = extrinsics[:3, 3]

    R_inv = R.T
    R_flip = Rotation.from_euler('z', 180, degrees=True).as_matrix()
    R_inv = R_flip @ R_inv
    t_inv = -R_inv @ t

    return R_inv.T, t_inv


def focal2fov(focal, pixels):
    return 2 * math.atan(pixels / (2 * focal))


def getWorld2View2(R, t, translate=np.array([.0, .0, .0]), scale=1.0):
    Rt = np.zeros((4, 4))
    Rt[:3, :3] = R.transpose()
    Rt[:3, 3] = t
    Rt[3, 3] = 1.0

    C2W = np.linalg.inv(Rt)
    cam_center = C2W[:3, 3]
    cam_center = (cam_center + translate) * scale
    C2W[:3, 3] = cam_center
    Rt = np.linalg.inv(C2W)
    return np.float32(Rt)

def getProjectionMatrix(znear, zfar, fovX, fovY):
    tanHalfFovY = math.tan((fovY / 2))
    tanHalfFovX = math.tan((fovX / 2))

    top = tanHalfFovY * znear
    bottom = -top
    right = tanHalfFovX * znear
    left = -right

    P = torch.zeros(4, 4)

    z_sign = 1.0

    P[0, 0] = 2.0 * znear / (right - left)
    P[1, 1] = 2.0 * znear / (top - bottom)
    P[0, 2] = (right + left) / (right - left)
    P[1, 2] = (top + bottom) / (top - bottom)
    P[3, 2] = z_sign
    P[2, 2] = z_sign * zfar / (zfar - znear)
    P[2, 3] = -(zfar * znear) / (zfar - znear)
    return P

def convert_cam_param_to_gs_format(
        cam_param_dict: Dict,
        device: torch.device,
    ) -> Dict:
    cam_extrinsics = cam_param_dict['extrinsics']
    cam_intrinsics = cam_param_dict['intrinsics']
    znear = cam_param_dict['near']
    zfar = cam_param_dict['far']
    R, T = extrinsic_rlbench_to_colmap(cam_extrinsics)
    focal_length_x, focal_length_y = abs(cam_intrinsics[0,0]), abs(cam_intrinsics[1,1])
    height, width = 256, 256
    FoVy = focal2fov(focal_length_y, height)
    FoVx = focal2fov(focal_length_x, width)
    trans=np.array([0.0, 0.0, 0.0])
    scale=1.0
    world_view_transform = torch.tensor(getWorld2View2(R, T, trans, scale)).transpose(0, 1)
    projection_matrix = getProjectionMatrix(
        znear=znear,
        zfar=zfar, fovX=FoVx,
        fovY=FoVy).transpose(0, 1)
    full_proj_transform = (
        world_view_transform.unsqueeze(0).bmm(projection_matrix.unsqueeze(0))).squeeze(0)
    camera_center = world_view_transform.inverse()[3, :3]
    
    # 计算内参 K（从 FoV 和分辨率恢复 fx, fy, cx, cy）
    fx = 0.5 * width / math.tan(FoVx * 0.5)
    fy = 0.5 * height / math.tan(FoVy * 0.5)
    cx = width * 0.5
    cy = height * 0.5
    K = torch.tensor(
        [
            [fx, 0.0, cx],
            [0.0, fy, cy],
            [0.0, 0.0, 1.0],
        ],
        device=device,
        dtype=torch.float32,
    )
    
    view_dict = {
        "FoVx": FoVx,
        "FoVy": FoVy,
        "image_height": height,
        "image_width": width,
        "world_view_transform": world_view_transform.to(device),
        "full_proj_transform": full_proj_transform.to(device),
        "camera_center": camera_center.to(device),
        "K": K,  # 内参矩阵 [3, 3]
        "R": R,
        "T": T,
        "znear": znear,
        "zfar": zfar,
    }
    return view_dict
