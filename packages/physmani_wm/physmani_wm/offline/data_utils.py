
from pathlib import Path
from . import rlbench_utils
from physmani_bench import io_utils
import einops
from typing import Dict, List, Any
import torch
from tqdm import tqdm
from torch.utils.data import Dataset
from torch.utils.data import DataLoader
from physmani_wm.sampling import sample_points

ARM2Joint = {
    (46, 0, 0): -1, # base
    (45, 0, 0): 0,
    (44, 0, 0): 1,
    (43, 0, 0): 2,
    (42, 0, 0): 3,
    (41, 0, 0): 4, 
    (40, 0, 0): 5,
    (39, 0, 0): 6,
    (35, 0, 0): 6, 
    (31, 0, 0): 7, # left tip
    (34, 0, 0): 8, # right tip
}

Joint2ARM = {v: [] for k, v in ARM2Joint.items()}
for k, v in ARM2Joint.items():
    Joint2ARM[v].append(k)

def read_data(
    episode_dir: str,
    frame_ids: List[int],
    cam_names: List[str],
    device: torch.device,
    dt: float,
) -> List[Dict]:
    '''
    Args:
        episode_dir (str)
        frame_ids (List[int])
        cam_names (List[str])
        device (torch.device)
        dt (float)
    Return:
        data_dict_list: List[Dict] = [{
            "images": torch.Tensor (M, 3, H, W) [0,1],
            "depths": torch.Tensor (M, 1, H, W) ,
            "pcds": torch.Tensor (M, 3, H, W) ,
            "views": List[Dict] (M, ),
            "frame_ids": torch.Tensor (M,),
            "cam_names": List[str] (M,),
            "dt": torch.Tensor (M,),
        }] (num_update_ids)
    '''
    data_dict_list = []
    min_fid, max_fid = min(frame_ids), max(frame_ids)
    normalize_fid_fn = lambda fid: fid * 0.050
    for frame_id in tqdm(frame_ids, desc="read_data"):
        data_dict = read_one_frame(
            episode_dir=episode_dir,
            frame_id=frame_id,
            cam_names=cam_names,
            normalize_fid_fn=normalize_fid_fn,
            device=device,
            dt=dt,
        )
        data_dict_list.append(data_dict)
    for i, data_dict in enumerate(data_dict_list):
        for k, v in data_dict.items():
            if isinstance(v, torch.Tensor):
                data_dict_list[i][k] = v.to(device)
    return data_dict_list

def read_one_frame(
        episode_dir,
        frame_id,
        cam_names,
        normalize_fid_fn,
        device,
        dt,
):
    data_dict = {
        "images": [],
        "masks": [],
        "depths": [],
        "pcds": [],
        "views": [],
        "frame_ids": [],
        "cam_names": [],
        "dt": [],
        "eepose": [],
        "openness": [],
    }
    for cam_name in cam_names:
        if cam_name in [
            "front", "left_shoulder", "right_shoulder", "overhead", "wrist"]:
            # fixed view camera
            low_dim_obs_path = Path(episode_dir) / "low_dim_obs.pkl"
            image_path = Path(episode_dir) / f"{cam_name}_rgb/{frame_id}.png"
            mask_path = Path(episode_dir) / f"{cam_name}_mask/{frame_id}.png"
            depth_path = Path(episode_dir) / f"{cam_name}_depth/{frame_id}.png"
            cam_param_dict = rlbench_utils.get_cam_param(low_dim_obs_path, cam_name, frame_id)
            view_dict = rlbench_utils.convert_cam_param_to_gs_format(cam_param_dict, device=device)
            eepose, openness, joints = rlbench_utils.get_eepose_openness_and_joints(low_dim_obs_path, frame_id)
        elif int(cam_name) in list(range(40)):
            # new view camera
            image_path = Path(episode_dir) / f"nerf_data/{frame_id}/images/{cam_name}.png"
            mask_path = Path(episode_dir) / f"nerf_data/{frame_id}/masks/{cam_name}.png"
            depth_path = Path(episode_dir) / f"nerf_data/{frame_id}/depths/{cam_name}.png"
            pose_path = Path(episode_dir) / f"nerf_data/{frame_id}/poses/{cam_name}.txt"
            if pose_path.exists():
                cam_param_dict = rlbench_utils.get_cam_param_from_txt(pose_path)
            else:
                pose_path = Path(episode_dir) / f"nerf_data/{frame_id}/poses/{cam_name}.pkl"
                view_dict = io_utils.read_pkl(pose_path)
                cam_param_dict = {
                    'intrinsics': view_dict['intrinsic'],
                    'extrinsics': view_dict['extrinsic'],
                    'near': view_dict['near'],
                    'far': view_dict['far'],
                }
            view_dict = rlbench_utils.convert_cam_param_to_gs_format(cam_param_dict, device=device)
        else:
            err_msg = f"Error: Cannot recognize cam_name={cam_name}"
            raise RuntimeError(err_msg)
        image = io_utils.read_image(image_path)
        image = einops.rearrange(image, 'h w c -> 1 c h w') / 255.0
        mask = io_utils.read_image(mask_path)
        mask = einops.rearrange(mask, 'h w c -> 1 c h w')
        depth_m = rlbench_utils.read_depth(depth_path, cam_param_dict, bool_metric=True)
        pcd = rlbench_utils.convert_depth_to_point_cloud(depth_m, cam_param_dict)
        depth_m = einops.rearrange(depth_m, 'h w -> 1 1 h w')
        pcd = einops.rearrange(pcd, 'h w c -> 1 c h w')
        data_dict['images'].append(torch.from_numpy(image))
        data_dict['masks'].append(torch.from_numpy(mask))
        data_dict['depths'].append(torch.from_numpy(depth_m))
        data_dict['pcds'].append(torch.from_numpy(pcd))
        data_dict['views'].append(view_dict)
        data_dict['frame_ids'].append(normalize_fid_fn(frame_id))
        data_dict['cam_names'].append(cam_name)
        data_dict['dt'].append(dt)
    data_dict['images'] = torch.cat(data_dict['images'], dim=0).float()
    data_dict['masks'] = torch.cat(data_dict['masks'], dim=0).float()
    data_dict['depths'] = torch.cat(data_dict['depths'], dim=0).float()
    data_dict['pcds'] = torch.cat(data_dict['pcds'], dim=0).float()
    data_dict['frame_ids'] = torch.tensor(data_dict['frame_ids']).float()
    data_dict['dt'] = torch.tensor(data_dict['dt']).float()
    data_dict['eepose'] = torch.tensor(eepose).float()
    data_dict['openness'] = torch.tensor(openness).float()
    data_dict['joints'] = torch.tensor(joints).float()
    # Stack viewmats and Ks from views for batched rendering
    data_dict['viewmats'] = torch.stack([v["world_view_transform"].T for v in data_dict['views']], dim=0)  # (M, 4, 4)
    data_dict['Ks'] = torch.stack([v["K"] for v in data_dict['views']], dim=0)  # (M, 3, 3)
    data_dict['image_height'] = data_dict['views'][0]["image_height"]
    data_dict['image_width'] = data_dict['views'][0]["image_width"]
    return data_dict

class PretrainDataset(Dataset):
    def __init__(self, data_dir: str, num_points: int, cam_names: list):
        """
        Initializes the PretrainDataset.

        Args:
            data_dir (str): The directory where the dataset is stored.
            num_points (int): The number of points to sample from the point cloud.
            cam_names (list): List of camera names to read frames from.
        """
        super().__init__()
        self._num_points = num_points
        self._data_dir = data_dir
        self._meta_info_list = self._get_meta_info_list(data_dir)
        self._cam_names = cam_names
    
    def _get_meta_info_list(self, data_dir: str) -> list:
        """
        Retrieves metadata information for all episodes in the dataset.

        Args:
            data_dir (str): The directory where the dataset is stored.

        Returns:
            list: A list of dictionaries containing metadata for each frame.
        """
        episode_dirs = list(Path(data_dir).glob('*/all_variations/episodes/episode*'))
        rtn_list = []
        for episode_dir in episode_dirs:
            # Initialize min_frame_id and max_frame_id for each episode
            min_frame_id = 0
            max_frame_id = max([int(itm.stem) for itm in Path(episode_dir).glob('front_rgb/*.png')])
            for frame_id in range(min_frame_id, max_frame_id-1):
                meta_info = {
                    "episode_dir": episode_dir,
                    "frame_id": frame_id,
                    "min_frame_id": min_frame_id,
                    "max_frame_id": max_frame_id,
                }
                rtn_list.append(meta_info)
        return rtn_list

    def __len__(self) -> int:
        """Returns the total number of frames in the dataset."""
        return len(self._meta_info_list)
    
    def __getitem__(self, idx: int) -> dict:
        """
        Retrieves a single item from the dataset.

        Args:
            idx (int): The index of the item to retrieve.

        Returns:
            dict: A dictionary containing the point cloud, RGB images, next frame images, and timestamps.
        """
        cam_names = self._cam_names
        meta_info = self._meta_info_list[idx]
        frame_id = meta_info['frame_id']
        episode_dir = meta_info['episode_dir']
        min_fid = meta_info['min_frame_id']
        max_fid = meta_info['max_frame_id']
        normalize_fid_fn = lambda fid: (fid - min_fid) / (max_fid - min_fid)
        next_frame_id = frame_id + 1
        
        # Read current and next frame data
        data_dict = read_one_frame(
            episode_dir=episode_dir,
            frame_id=frame_id,
            cam_names=cam_names,
            normalize_fid_fn=normalize_fid_fn,
            device=torch.device('cpu'),
        )
        
        # Check if next frame ID is valid
        if next_frame_id >= max_fid:
            raise IndexError(f"Next frame ID {next_frame_id} exceeds max frame ID {max_fid - 1}.")

        data_dict_next = read_one_frame(
            episode_dir=episode_dir,
            frame_id=next_frame_id,
            cam_names=cam_names,
            normalize_fid_fn=normalize_fid_fn,
            device=torch.device('cpu'),
        )
        
        views = data_dict['views']
        xyz = einops.rearrange(data_dict['pcds'], 'm c h w -> (m h w) c')
        rgb = einops.rearrange(data_dict['images'], 'm c h w -> (m h w) c')
        
        # Sample points from the point cloud
        select_index = sample_points(N=xyz.shape[0], target_N=self._num_points)
        xyz = xyz[select_index]
        rgb = rgb[select_index]
        
        next_image = data_dict_next['images']
        next_depth = data_dict_next['depths']
        
        # Normalize timestamps
        t = normalize_fid_fn(frame_id)
        next_t = normalize_fid_fn(next_frame_id)
        dt = next_t - t
        
        return {
            'xyz': xyz,  # (N, 3)
            'rgb': rgb,  # (N, 3)
            'next_image': next_image,  # (M, 3, H, W) # range (0, 1)
            'next_depth': next_depth,  # (M, 1, H, W)
            't': t,  # (1,)
            'dt': dt,  # (1,)
            'views': views  # List (M)
        }

    def load_data_to(self, data_dict, device):
        for view in data_dict['views']:
            for k in [
                "world_view_transform", "full_proj_transform", "camera_center"
                ]:
                view[k] = view[k].to(device)
        data_dict = {k: v.to(device) if k != 'views' else v for k, v in data_dict.items()}
        return data_dict
        
def build_pretrain_dataloader(data_dir: str, num_points: int, cam_names: List, batch_size: int) -> DataLoader:
    """
    Builds a DataLoader for the PretrainDataset.

    Args:
        data_dir (str): The directory where the dataset is stored.
        batch_size (int): The number of samples per batch.

    Returns:
        DataLoader: A DataLoader instance for the PretrainDataset.
    """
    dataset = PretrainDataset(
        data_dir=data_dir,
        num_points=num_points,
        cam_names=cam_names,
    )
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    return dataloader

def collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function to combine individual data samples into a batch.

    Args:
        batch (List[Dict[str, Any]]): A list of data samples from the dataset.

    Returns:
        Dict[str, Any]: A dictionary containing batched data.
    """
    # Initialize lists to store batch data
    all_xyz = []
    all_rgb = []
    all_next_images = []
    all_next_depths = []
    all_t = []
    all_dt = []
    all_views = []

    # Iterate over each sample in the batch
    for sample in batch:
        all_xyz.append(sample['xyz'])
        all_rgb.append(sample['rgb'])
        all_next_images.append(sample['next_image'])
        all_next_depths.append(sample['next_depth'])
        all_t.append(sample['t'])
        all_dt.append(sample['dt'])
        all_views.extend(sample['views'])  # Extend views list

    # Stack xyz and rgb data
    all_xyz = torch.stack(all_xyz)  # Shape: (B, N, 3)
    all_rgb = torch.stack(all_rgb)    # Shape: (B, N, 3)
    
    # Stack next images and depths (assuming they have the same shape across the batch)
    all_next_images = torch.cat(all_next_images, dim=0)  # Shape: (Total_M, 3, H, W)
    all_next_depths = torch.cat(all_next_depths, dim=0)  # Shape: (Total_M, 1, H, W)

    # Convert timestamps and deltas to tensors
    all_t = torch.tensor(all_t)  # Shape: (B,)
    all_dt = torch.tensor(all_dt)  # Shape: (B,)

    return {
        'xyz': all_xyz,              # (B, N, 3)
        'rgb': all_rgb,              # (B, N, 3)
        'next_image': all_next_images,  # (Total_M, 3, H, W)
        'next_depth': all_next_depths,  # (Total_M, 1, H, W)
        't': all_t,                  # (B,)
        'dt': all_dt,                # (B,)
        'views': all_views            # Combined list of views
    }

def get_mask_with_obj_indices_ts(
        obj: torch.Tensor,
        indices: List[List[int]],
    ) -> torch.BoolTensor:
    '''
    Args:
        obj: torch.Tensor (B, N, 3) or (N, 3)
        indices: List[List[int]] (n_indices, 3)
    Return:
        mask: torch.BoolTensor (B, N) or (N)
    '''
    indices_tensor = torch.tensor(indices, dtype=obj.dtype, device=obj.device)  # (n_indices, 3)
    if obj.dim() == 3:  # (B, N, 3)
        obj_exp = obj.unsqueeze(2)  # (B, N, 1, 3)
        indices_exp = indices_tensor.unsqueeze(0).unsqueeze(0)  # (1, 1, n_indices, 3)
        match = (obj_exp == indices_exp).all(dim=-1)  # (B, N, n_indices)
        mask = match.any(dim=-1)  # (B, N)
    elif obj.dim() == 2:  # (N, 3)
        obj_exp = obj.unsqueeze(1)  # (N, 1, 3)
        indices_exp = indices_tensor.unsqueeze(0)  # (1, n_indices, 3)
        match = (obj_exp == indices_exp).all(dim=-1)  # (N, n_indices)
        mask = match.any(dim=-1)  # (N,)
    else:
        raise ValueError(f"obj must be of shape (B, N, 3) or (N, 3), but got {obj.shape}")
    return mask
