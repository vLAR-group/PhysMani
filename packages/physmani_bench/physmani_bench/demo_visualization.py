from typing import Dict

import numpy as np
import torch
from matplotlib import pyplot as plt
from PIL import Image, ImageDraw

from physmani_bench.io_utils import read_pkl

def RGB2SH(rgb):
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0

def quaternion_xyzw_to_matrix(r: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternion to rotation matrix
    Args:
        r: (K, 4) [x, y, z, w]
    Return:
        R: (K, 3, 3)
    """
    return quaternion_wxyz_to_matrix(r[..., [3, 0, 1, 2]])

def quaternion_wxyz_to_matrix(r: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternion to rotation matrix
    Args:
        r: (K, 4) [w, x, y, z]
    Return:
        R: (K, 3, 3)
    """
    norm = torch.sqrt(r[:,0]*r[:,0] + r[:,1]*r[:,1] + r[:,2]*r[:,2] + r[:,3]*r[:,3])

    q = r / norm[:, None]
    device = r.device

    R = torch.zeros((q.size(0), 3, 3), device=device)

    r = q[:, 0]
    x = q[:, 1]
    y = q[:, 2]
    z = q[:, 3]

    R[:, 0, 0] = 1 - 2 * (y*y + z*z)
    R[:, 0, 1] = 2 * (x*y - r*z)
    R[:, 0, 2] = 2 * (x*z + r*y)
    R[:, 1, 0] = 2 * (x*y + r*z)
    R[:, 1, 1] = 1 - 2 * (x*x + z*z)
    R[:, 1, 2] = 2 * (y*z - r*x)
    R[:, 2, 0] = 2 * (x*z - r*y)
    R[:, 2, 1] = 2 * (y*z + r*x)
    R[:, 2, 2] = 1 - 2 * (x*x + y*y)
    return R

def construct_pose_gs_dict(
    eepose: torch.Tensor,
    ) -> Dict:
    '''
    Args:
        action: torch.Tensor (7+) [x,y,z,qx,qy,qz,qw,...]
    Return:
        xyz_rgb: torch.Tensor (300, 6) [x,y,z,r,g,b]
    '''
    # Extract translation and rotation from action
    t = eepose[:3]
    q = eepose[3:7]

    # Convert quaternion to rotation matrix
    R = quaternion_xyzw_to_matrix(q.unsqueeze(0))[0]

    # Create the base coordinate axes
    num_points = 100
    x_axis = torch.zeros((num_points, 3))
    y_axis = torch.zeros((num_points, 3))
    z_axis = torch.zeros((num_points, 3))

    x_axis[:, 0] = torch.linspace(0, 0.1, num_points)
    y_axis[:, 1] = torch.linspace(0, 0.1, num_points)
    z_axis[:, 2] = torch.linspace(0, 0.1, num_points)

    # Concatenate the axes
    base_xyz = torch.cat([x_axis, y_axis, z_axis], dim=0).to(R.device)

    # Apply rotation and translation
    rotated_xyz = (R @ base_xyz.T).T + t

    # Create the colors for the axes
    x_rgb = torch.zeros((num_points, 3))
    y_rgb = torch.zeros((num_points, 3))
    z_rgb = torch.zeros((num_points, 3))

    # Red for x, Green for y, Blue for z
    x_rgb[:, 0] = 1.0
    y_rgb[:, 1] = 1.0
    z_rgb[:, 2] = 1.0

    base_rgb = torch.cat([x_rgb, y_rgb, z_rgb], dim=0).to(R.device)

    # Combine the transformed points and colors
    xyz_rgb = torch.cat([rotated_xyz, base_rgb], dim=1)

    means3D = rotated_xyz
    means2D = torch.zeros_like(means3D, requires_grad=True)
    try:
        means2D.retain_grad()
    except:
        pass
    shs = RGB2SH(base_rgb)
    shs_16 = torch.zeros(
        (shs.shape[0], 16, 3),
        dtype=shs.dtype, device=shs.device)
    shs_16[:, 0, :] = shs
    opacity = torch.ones_like(base_rgb[:, :1])
    scales = torch.ones_like(base_rgb) * 0.004
    rotations = torch.zeros((shs_16.shape[0], 4), dtype=shs.dtype, device=shs.device)
    rotations[:, 0] = 1
    valid = torch.ones_like(base_rgb[:, 0]).bool()
    return {
        "means3D": means3D,
        "means2D": means2D,
        "sh": shs_16,
        "rgb": base_rgb,
        "opacity": opacity,
        "scales": scales,
        "rotations": rotations,
        "valid": valid,
}

def _world_points_to_uv(
    points_xyz: np.ndarray,
    extrinsics: np.ndarray,
    intrinsics: np.ndarray,
    z_eps: float = 1e-5,
) -> tuple:
    """Project world points to image uv coordinates."""
    R = np.asarray(extrinsics, dtype=np.float64)[:3, :3]
    t = np.asarray(extrinsics, dtype=np.float64)[:3, 3]
    K = np.asarray(intrinsics, dtype=np.float64)
    fx = float(K[0, 0])
    fy = float(K[1, 1])
    cx = float(K[0, 2])
    cy = float(K[1, 2])
    pw = np.asarray(points_xyz, dtype=np.float64).reshape(-1, 3)
    pc = (pw - t) @ R
    z = pc[:, 2]
    valid = z > z_eps
    u = np.zeros(len(pc), dtype=np.float64)
    v = np.zeros(len(pc), dtype=np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        u[valid] = fx * pc[valid, 0] / z[valid] + cx
        v[valid] = fy * pc[valid, 1] / z[valid] + cy
    return u, v, valid


def _draw_gs_axes_on_rgb_hwc(
    rgb_hwc: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    valid: np.ndarray,
    axis_rgb: np.ndarray,
    num_per_axis: int = 100,
    line_width: int = 2,
) -> np.ndarray:
    """Draw projected axis polylines from construct_pose_gs_dict on RGB image."""
    h, w = rgb_hwc.shape[:2]
    im = Image.fromarray(np.ascontiguousarray(rgb_hwc))
    draw = ImageDraw.Draw(im)
    n_axis_rgb = axis_rgb.shape[0]
    assert n_axis_rgb == num_per_axis * 3
    for a in range(3):
        lo = a * num_per_axis
        hi = lo + num_per_axis
        col = axis_rgb[lo]
        fill = tuple(int(np.clip(float(c) * 255.0, 0, 255)) for c in col[:3])
        for i in range(lo, hi - 1):
            if not (valid[i] and valid[i + 1]):
                continue
            ui, vi = int(round(u[i])), int(round(v[i]))
            uj, vj = int(round(u[i + 1])), int(round(v[i + 1]))
            if not (0 <= ui < w and 0 <= vi < h and 0 <= uj < w and 0 <= vj < h):
                continue
            draw.line([(ui, vi), (uj, vj)], fill=fill, width=line_width)
    return np.asarray(im)


def visualize_demo_data(episode_dir, frame_id, vis_dir, camera_names):
    from physmani_bench.episode_io import EpisodeReader
    cam_param_dict = EpisodeReader.get_cam_param_dict(
        camera_names=camera_names,
        episode_dir=episode_dir,
        episode_hf=None,
    )
    observations = {}
    for cam_name in camera_names:
        # (256, 256, 3) in range [-1,1]
        rgb = EpisodeReader.read_rgb_data(
            episode_dir, cam_name, frame_id)
        # (256, 256)
        depth = EpisodeReader.read_depth_data(
            episode_dir, cam_name, frame_id, cam_param_dict)
        # (256, 256, 3)
        pcd = EpisodeReader.read_pcd_data(
            episode_dir, cam_name, frame_id, cam_param_dict)
        mask = EpisodeReader.read_mask_data(
            episode_dir, cam_name, frame_id)
        observations[cam_name] = {
            'rgb': rgb, # (h, w, 3) in range [-1, 1]
            'depth': depth, # (h, w)
            'pcd': pcd, # (h, w, 3)
            'mask': mask,
        }
    # visualize expert trajectory
    expert_info = read_pkl(episode_dir / "expert_info" / f"{frame_id}.pkl")
    expert_traj = expert_info["trajectory"]
    if isinstance(expert_traj, torch.Tensor):
        expert_pose_8 = expert_traj.detach().cpu().to(torch.float32).reshape(-1)[:8]
    else:
        expert_pose_8 = torch.as_tensor(
            np.asarray(expert_traj, dtype=np.float32).reshape(-1)[:8],
            dtype=torch.float32,
        )
    gs_dict = construct_pose_gs_dict(expert_pose_8)
    means_gt = gs_dict["means3D"].detach().cpu().numpy()
    axis_rgb_gt = gs_dict["rgb"].detach().cpu().numpy()
    # visualize current gripper
    low_dim_obs = read_pkl(episode_dir / "low_dim_obs.pkl")._observations[frame_id]
    # gripper_pose = low_dim_obs.gripper_pose
    # gripper_open = low_dim_obs.gripper_open
    # joint_positions = low_dim_obs.joint_positions

    # visualize image with the following
    vis_rgb = []
    for cam_name in camera_names:
        rgb_hwc = (
            (np.asarray(observations[cam_name]['rgb'], dtype=np.float32) / 2.0 + 0.5) * 255.0
        ).clip(0, 255).astype(np.uint8)
        cam_j = cam_param_dict[cam_name]
        u, v, valid = _world_points_to_uv(
            means_gt, cam_j["extrinsics"], cam_j["intrinsics"])
        rgb_hwc = _draw_gs_axes_on_rgb_hwc(
            rgb_hwc, u, v, valid, axis_rgb_gt)
        vis_rgb.append(rgb_hwc)
    vis_depth = [observations[cam_name]['depth'][...,None].repeat(1,1,3) for cam_name in camera_names]
    vis_mask = [observations[cam_name]['mask'] for cam_name in camera_names]
    # concate images into three rows and save
    vis_rgb = np.concatenate(vis_rgb, axis=1)
    vis_depth = np.concatenate(vis_depth, axis=1)
    vis_depth = (vis_depth - vis_depth.min()) / (vis_depth.max() - vis_depth.min())
    vis_depth = vis_depth * 255
    vis_mask = np.concatenate(vis_mask, axis=1)
    vis_image = np.concatenate([vis_rgb, vis_depth, vis_mask], axis=0).astype(np.uint8)

    front_rgb = observations['front']['rgb'] / 2 + 0.5
    front_pcd = observations['front']['pcd']
    front_rgb = front_rgb.reshape(-1, 3)
    front_pcd = front_pcd.reshape(-1, 3)
    fig = plt.figure(figsize=(15, 5))
    ax = fig.add_subplot(121, projection='3d')
    ax.scatter(front_pcd[:, 0], front_pcd[:, 1], front_pcd[:, 2],
            c=front_rgb, s=20, alpha=0.3, label='Point Cloud')
    gs_dict = construct_pose_gs_dict(expert_pose_8)
    means3D = gs_dict['means3D'].numpy()
    rgb = gs_dict['rgb'].numpy()
    ax.scatter(
        means3D[:, 0],
        means3D[:, 1],
        means3D[:, 2],
        c=rgb,
        s=20,
        alpha=0.3,
        label='Expert Trajectory')
    center_x, center_y, center_z = expert_traj.reshape(-1)[:3]
    zoom_range = 0.1
    stage = expert_info['stage']
    tip_cur_position = expert_info['debug_info']['tip_cur_position']
    target_position = expert_info['debug_info']['tar_position']
    t = expert_info['debug_info']['t']
    dist_tar_to_wp = np.linalg.norm(target_position - expert_traj.reshape(-1)[:3].numpy())
    dist_tip_to_tar = np.linalg.norm(tip_cur_position - target_position)
    ax.set_xlim(center_x - zoom_range, center_x + zoom_range)
    ax.set_ylim(center_y - zoom_range, center_y + zoom_range)
    ax.set_zlim(center_z - zoom_range, center_z + zoom_range)
    ax.set_title(f"Stage: {stage}, dist_tar_to_wp: {dist_tar_to_wp:.2f}, t: {t:.2f}")
    ax = fig.add_subplot(122)
    ax.imshow(front_rgb.reshape(256, 256, 3))
    ax.set_title(f"dist_tip_to_tar: {dist_tip_to_tar:.2f}")

    # convert fig into np.ndarray
    fig.canvas.draw()
    data = np.frombuffer(fig.canvas.tostring_rgb(), dtype=np.uint8)
    data = data.reshape(fig.canvas.get_width_height()[::-1] + (3,))
    plt.close()

    # resize and concate data and vis_image vertically
    data = Image.fromarray(data)
    data = data.resize((vis_image.shape[1], int(vis_image.shape[0]/2)))
    vis_image = np.concatenate([vis_image, np.array(data)], axis=0)
    vis_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(vis_image).save(vis_dir / f"{frame_id}.png")
    return
