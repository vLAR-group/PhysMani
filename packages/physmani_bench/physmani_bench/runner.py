"""Shared rollout helpers for benchmark collection and evaluation."""

from typing import Dict, List

import einops
import torch

from physmani_bench.env import convert_depth_to_pcd


def update_actioner_kwargs_init_frames(
    rgb,
    pcd,
    gripper,
    num_future_obs,
    num_future_downsample_factor,
    bool_wm_predict_velmappc,
) -> Dict:
    if not bool_wm_predict_velmappc:
        raise NotImplementedError
        # B,ncam,3+1,h,w
        # (1,T,ncam,c,h,w)
        actioner_kwargs = {
            # range -1, 1
            "next_rgb_obs": rgb[:,:,:3].unsqueeze(1)\
                .repeat(1, num_future_obs, 1, 1, 1, 1),
            "next_pcd_obs": pcd.unsqueeze(1)\
                .repeat(1, num_future_obs, 1, 1, 1, 1),
            "next_mask_obs": None,
            "next_gripper": gripper.unsqueeze(1)\
                .repeat(1, num_future_obs, 1),
        }
        actioner_kwargs['next_mask_obs'] = torch.ones_like(
            actioner_kwargs['next_rgb_obs'][:, :, :, :1]
        )
        actioner_kwargs["next_frame_relative_id"] = torch.tensor(
            [
                (i+1)*num_future_downsample_factor
                for i in range(actioner_kwargs['next_rgb_obs'].shape[1])
            ]
        )[None]
    else:
        num_samples = 30000
        pcd = einops.rearrange(pcd, "b n c h w -> (b n h w) c")
        num_points = pcd.shape[0]
        if num_points > num_samples:
            # Random permutation and take first num_samples
            indices = torch.randperm(num_points)[:num_samples]
            sampled_pcd = pcd[indices]
        else:
            # Sample with replacement
            indices = torch.randint(0, num_points, (num_samples,))
            sampled_pcd = pcd[indices]
        # Pad to 9 dimensions (xyz + 6 zeros for velocity)
        velmap_pc = torch.zeros((num_samples, 9), dtype=pcd.dtype)
        velmap_pc[:, :3] = sampled_pcd
        actioner_kwargs = {
            'velmap_pc': velmap_pc.unsqueeze(0)
        }
    return actioner_kwargs

def update_actioner_kwargs_subsequent_frames(
        wm_output,
        world_model,
        num_future_downsample_factor,
        dt,
        num_future_obs,
        bool_wm_predict_velmappc,
    ) -> Dict:
    if not bool_wm_predict_velmappc:
        raise NotImplementedError
        next_rgb, next_pcd, next_mask, next_gripper = select_next_obs(
            wm_output=wm_output,
            views=world_model._views_dict["views"],
            cur_t=world_model.cur_t,
            num_future_downsample_factor=num_future_downsample_factor,
            dt=dt,
            num_future_obs=num_future_obs,
        )
        actioner_kwargs = {
            "next_rgb_obs": next_rgb[None], # [1, num_future_frames, ncam, 3, H, W]
            "next_pcd_obs": next_pcd[None], # [1, num_future_frames, ncam, 3, H, W]
            "next_mask_obs": next_mask, # Nones
            "next_gripper": next_gripper[None], # [1, num_future_frames, 8]
        }
        actioner_kwargs['next_mask_obs'] = torch.ones_like(
            actioner_kwargs['next_rgb_obs'][:, :, :, :1]
        )
        actioner_kwargs["next_frame_relative_id"] = torch.tensor(
            [
                (i+1)*num_future_downsample_factor
                for i in range(actioner_kwargs['next_rgb_obs'].shape[1])
            ]
        )[None]
    else:
        actioner_kwargs = {
            'velmap_pc': torch.stack(wm_output['velmappc_list']),
        }
        return actioner_kwargs

def select_next_obs(
    wm_output: Dict,
    views: List[Dict],
    cur_t: float,
    num_future_downsample_factor: int,
    dt: float,
    num_future_obs,
):
    '''
    Args:
        wm_output: dict
        views: List[Dict]
        cur_t: float, e.g. 0.50
        num_future_downsample_factor: int e.g. 10
        dt: float, e,g. 0.05
        num_future_obs: int, e.g. 3
    Return:
        next_rgb: torch.Tensor [num_future_obs, ncam, 3, H, W] (range [-1, 1])
        next_pcd: torch.Tensor [num_future_obs, ncam, 3, H, W]
        next_mask: None
        next_gripper: torch.Tensor [num_future_obs, 8]
    '''
    # select next obs
    rel_timesteps = torch.tensor(wm_output['target_time_list']) - cur_t
    select_rel_timesteps = torch.tensor([(itm+1)* num_future_downsample_factor * dt for itm in range(num_future_obs)])
    diff = torch.abs(rel_timesteps.unsqueeze(0) - select_rel_timesteps.unsqueeze(1)) 
    select_indices = torch.argmin(diff, dim=1) 
    selected_diffs = diff[torch.arange(diff.shape[0]), select_indices]
    err_msg = "Error: cannot find suitable next obs according to rel_timesteps"
    assert not torch.any(selected_diffs > 1e-3), err_msg
    next_rgb = [wm_output['image_list'][itm] for itm in select_indices]
    next_depth = [wm_output['depth_list'][itm] for itm in select_indices]
    next_pcd = []
    next_gripper = [
        torch.cat([wm_output['eepose_list'][itm], wm_output['openness_list'][itm]], dim=0)
        for itm in select_indices]
    for itm in next_depth:
        next_pcd_multi_cam = []
        for itm_, view_dict in zip(itm, views):
            # itm_ [1, 1, H, W] -> depth_m [H,W]
            next_pcd_single_cam = convert_depth_to_pcd(
                depth_m=itm_[0,0].cpu().numpy(),
                view_dict=view_dict,
            )
            next_pcd_single_cam = einops.rearrange(
                next_pcd_single_cam,
                "h w c -> 1 1 c h w",
            )
            # next_pcd_single_cam [1, 1, 3, H, W]
            next_pcd_multi_cam.append(torch.from_numpy(next_pcd_single_cam))
        next_pcd.append(next_pcd_multi_cam)
    # next_rgb: List[List[torch.Tensor]] : (1,1,3,h,w) -> torch.Tensor (b, ncam, 3 h w)
    next_rgb_tensor = torch.stack(
        [torch.stack(itm, dim=0) for itm in next_rgb],
        dim=0)
    next_rgb_tensor = next_rgb_tensor.squeeze(2).squeeze(2)
    next_rgb_tensor = next_rgb_tensor * 2 - 1 # in [-1, 1]
    next_pcd_tensor = torch.stack(
        [torch.stack(itm, dim=0) for itm in next_pcd],
        dim=0)
    next_pcd_tensor = next_pcd_tensor.squeeze(2).squeeze(2)
    next_mask_tensor = None
    next_gripper_tensor = torch.stack(next_gripper, dim=0)
    return next_rgb_tensor, next_pcd_tensor, next_mask_tensor, next_gripper_tensor
