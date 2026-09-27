from pathlib import Path
from typing import Dict

import h5py
import numpy as np
import torch

from rlbench.backend.const import DEPTH_SCALE
from rlbench.backend.utils import (
    DEFAULT_GRAY_SCALE_FACTOR,
    DEFAULT_RGB_SCALE_FACTOR,
)

from physmani_bench import io_utils
from physmani_bench.env import pointcloud_from_depth_and_camera_params_inplace


def image_to_float_array_inplace(image, scale_factor=None):
    """
    Args:
        image: np.ndarray, shape (H, W, 3) or (H, W) [0-255] np.uint8
    Consistent with (have checked with 1k data frames)
        from rlbench.backend.utils import image_to_float_array
        depth = image_to_float_array(depth_uint8)
        depth = np.ascontiguousarray(depth, dtype=np.float32)
    """
    arr = np.asarray(image)  # 避免不必要拷贝
    if arr.ndim == 3 and arr.shape[2] == 3:
        if scale_factor is None:
            scale_factor = DEFAULT_RGB_SCALE_FACTOR
        # 避免大广播: 通道分开+位移组合，控制 dtype
        r = arr[..., 0].astype(np.uint32, copy=False)
        g = arr[..., 1].astype(np.uint32, copy=False)
        b = arr[..., 2].astype(np.uint32, copy=False)
        val = (r << 16) | (g << 8) | b
        out = val.astype(np.float32)  # 转 float 一次
    else:
        if scale_factor is None:
            scale_factor = DEFAULT_GRAY_SCALE_FACTOR[arr.dtype.type]
        out = arr.astype(np.float32, copy=False)
    out /= scale_factor  # 就地除法，避免再分配
    return out


class EpisodeReader:
    """Read observations and camera calibration from recorded episodes."""

    @staticmethod
    def get_cam_param_dict(camera_names, episode_dir: str, episode_hf: h5py.File = None) -> Dict:
        '''
        Args:
            episode: str
        Returns:
            cam_param_dict: Dict,
        '''
        assert 'wrist' not in camera_names, 'wrist camera is not supported'
        if episode_hf is not None:
            cam_param_h5 = episode_hf['cam_params']
            cam_param_dict = {}
            for cam_name in camera_names:
                cam_param_dict[cam_name] = {
                    'extrinsics': cam_param_h5[cam_name]['extrinsics'][:],
                    'intrinsics': cam_param_h5[cam_name]['intrinsics'][:],
                    'near': cam_param_h5[cam_name]['near'],
                    'far': cam_param_h5[cam_name]['far'],
                }
            return cam_param_dict
        elif (Path(episode_dir)/'data.h5').exists():
            with h5py.File(Path(episode_dir) / 'data.h5', 'r') as episode_hf:
                cam_param_h5 = episode_hf['cam_params']
                cam_param_dict = {}
                for cam_name in camera_names:
                    cam_param_dict[cam_name] = {
                        'extrinsics': cam_param_h5[cam_name]['extrinsics'][:],
                        'intrinsics': cam_param_h5[cam_name]['intrinsics'][:],
                        'near': cam_param_h5[cam_name]['near'],
                        'far': cam_param_h5[cam_name]['far'],
                    }
                return cam_param_dict
        low_dim_obs = io_utils.read_pkl(Path(episode_dir) / 'low_dim_obs.pkl')
        cam_param_dict = {}
        for cam_name in camera_names:
            if cam_name in ['front', 'left_shoulder', 'right_shoulder', 'overhead']:
                cam_param_dict[cam_name] = {
                    'extrinsics': low_dim_obs[0].misc[f'{cam_name}_camera_extrinsics'],
                    'intrinsics': low_dim_obs[0].misc[f'{cam_name}_camera_intrinsics'],
                    'near': low_dim_obs[0].misc[f'{cam_name}_camera_near'],
                    'far': low_dim_obs[0].misc[f'{cam_name}_camera_far'],
                }
            elif cam_name.isdigit():
                pose_dict = io_utils.read_pkl(Path(episode_dir) / f'nerf_data/0/poses/{cam_name}.pkl')
                extrinsics = pose_dict['extrinsic']
                intrinsics = pose_dict['intrinsic']
                near = pose_dict['near']
                far = pose_dict['far']
                cam_param_dict[cam_name] = {
                    'extrinsics': extrinsics,
                    'intrinsics': intrinsics,
                    'near': near,
                    'far': far,
                }
            else:
                err_msg = f"Error: cannot recognize cam_name={cam_name}"
                raise RuntimeError(err_msg)
        return cam_param_dict

    @staticmethod
    def read_rgb_data(
        episode_dir: Path,
        cam_name: str,
        frame_id: int,
    ) -> torch.Tensor:
        '''
        Args:
            episode_dir: Path,
            cam_name: str,
            frame_id: int,
        Returns:
            rgb: torch.Tensor, (256, 256, 3) [-1,1]
        '''
        if cam_name in ['front', 'left_shoulder', 'right_shoulder', 'wrist', 'overhead']:
            rgb_path = Path(episode_dir) / f'{cam_name}_rgb/{frame_id}.png'
        elif cam_name.isdigit():
            rgb_path = Path(episode_dir) / f'nerf_data/{frame_id}/images/{cam_name}.png'
        else:
            raise ValueError(f'Invalid cam_name: {cam_name}')
        rgb = io_utils.read_image(rgb_path)
        rgb = rgb / 255.0 * 2 - 1
        return torch.from_numpy(rgb)

    @staticmethod
    def read_mask_data(
        episode_dir: Path,
        cam_name: str,
        frame_id: int,
    ) -> torch.Tensor:
        '''
        Args:
            episode_dir: Path,
            cam_name: str,
            frame_id: int,
        Returns:
            mask: torch.Tensor, (256, 256, 3) [0, 255]
        '''
        if cam_name in ['front', 'left_shoulder', 'right_shoulder', 'wrist', 'overhead']:
            mask_path = Path(episode_dir) / f'{cam_name}_mask/{frame_id}.png'
        elif cam_name.isdigit():
            mask_path = Path(episode_dir) / f'nerf_data/{frame_id}/masks/{cam_name}.png'
        else:
            raise ValueError(f'Invalid cam_name: {cam_name}')
        mask = io_utils.read_image(mask_path)
        return torch.from_numpy(mask)

    @staticmethod
    def read_pcd_data(
            episode_dir: Path,
            cam_name: str,
            frame_id: int,
            cam_param_dict: Dict,
            depth_uint8: np.ndarray = None,
        ) -> torch.Tensor:
        '''
        Args:
            episode_dir: Path,
            cam_name: str,
            frame_id: int,
            cam_param_dict: Dict,
        Returns:
            pcd: torch.Tensor, (256, 256, 3)
        '''
        if depth_uint8 is None:
            if cam_name in ['front', 'left_shoulder', 'right_shoulder', 'wrist', 'overhead']:
                depth_path = Path(episode_dir) / f'{cam_name}_depth/{frame_id}.png'
            elif cam_name.isdigit():
                depth_path = Path(episode_dir) / f'nerf_data/{frame_id}/depths/{cam_name}.png'
            else:
                raise ValueError(f'Invalid cam_name: {cam_name}')
            depth = image_to_float_array_inplace(io_utils.read_image(depth_path), DEPTH_SCALE)
        else:
            depth = image_to_float_array_inplace(depth_uint8, DEPTH_SCALE)

        if isinstance(cam_param_dict, dict):
            extrinsics = cam_param_dict[cam_name][f'extrinsics']
            intrinsics = cam_param_dict[cam_name][f'intrinsics']
            near = cam_param_dict[cam_name][f'near']
            far = cam_param_dict[cam_name][f'far']
        elif isinstance(cam_param_dict, h5py._hl.group.Group):
            extrinsics = cam_param_dict[cam_name][f'extrinsics'][...]
            intrinsics = cam_param_dict[cam_name][f'intrinsics'][...]
            near = cam_param_dict[cam_name][f'near'][...]
            far = cam_param_dict[cam_name][f'far'][...]
        else:
            raise ValueError(f'Invalid cam_param_dict: {cam_param_dict}')
        depth_m = near + depth * (far - near)
        pcd = pointcloud_from_depth_and_camera_params_inplace(
            depth_m,
            extrinsics,
            intrinsics,
        )
        # clamp x and y channels
        pcd[..., 0] = np.clip(pcd[..., 0], -2.5, 2.5)
        pcd[..., 1] = np.clip(pcd[..., 1], -2.5, 2.5)
        pcd[..., 2] = np.clip(pcd[..., 2], 0, 2)
        return torch.from_numpy(pcd)

    @staticmethod
    def read_depth_data(
            episode_dir: Path,
            cam_name: str,
            frame_id: int,
            cam_param_dict: Dict,
            bool_read_uint8: bool = False,
        ) -> torch.Tensor:
        '''
        Args:
            episode_dir: Path,
            cam_name: str,
            frame_id: int,
            cam_param_dict: Dict,
        Returns:
            depth: torch.Tensor, (256, 256) in unit meters / (256, 256, 3) in range [0, 255]
        '''
        if cam_name in ['front', 'left_shoulder', 'right_shoulder', 'wrist', 'overhead']:
            depth_path = Path(episode_dir) / f'{cam_name}_depth/{frame_id}.png'
        elif cam_name.isdigit():
            depth_path = Path(episode_dir) / f'nerf_data/{frame_id}/depths/{cam_name}.png'
        else:
            raise ValueError(f'Invalid cam_name: {cam_name}')
        if bool_read_uint8:
            depth_uint8 = io_utils.read_image(depth_path)
            return torch.from_numpy(depth_uint8)
        else:
            depth = image_to_float_array_inplace(io_utils.read_image(depth_path), DEPTH_SCALE)
            near = cam_param_dict[cam_name][f'near']
            far = cam_param_dict[cam_name][f'far']
            depth_m = near + depth * (far - near)
            return torch.from_numpy(depth_m).float()
