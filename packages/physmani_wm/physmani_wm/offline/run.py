import fire
import torch
import torch.cuda.nvtx as nvtx
import numpy as np
from typing import List, Dict, Tuple
from pathlib import Path
import inspect
from ngv_utils import common_utils, gs_utils, metric_utils, data_utils, network_utils
from network.freegave import FreeGave
from tqdm import tqdm
import re
import einops

def get_eval_dict_save_name(cur_t: float, tar_t: float, unnormalize_fid_fn) -> str:
    cur_step = unnormalize_fid_fn(cur_t)
    tar_step = unnormalize_fid_fn(tar_t)
    return f"eval_dict_cur_step{cur_step}_tar_step{tar_step}.pkl"

def get_vmap_dict_save_name(cur_t: float, tar_t: float, unnormalize_fid_fn) -> str:
    cur_step = unnormalize_fid_fn(cur_t)
    tar_step = unnormalize_fid_fn(tar_t)
    return f"vmap_dict_cur_step{cur_step}_tar_step{tar_step}.npz"

def parse_eval_dict_save_name(save_name: str, normalize_fid_fn) -> Tuple[float, float]:
    cur_t = normalize_fid_fn(re.search(r'cur_step(\d+\.\d+)', save_name))
    tar_t = normalize_fid_fn(re.search(r'tar_step(\d+\.\d+)', save_name))
    if cur_t is None or tar_t is None:
        raise ValueError(f"Invalid save name: {save_name}")
    return float(cur_t.group(1)), float(tar_t.group(1))

def visualize_evaluation_result(
        eval_dict: Dict,
        data_dict: Dict,
        log_dir: str,
        surfix: str="",
        unnormalize_fid_fn=None,
    ) -> None:
    psnr_list = eval_dict['psnr_list']
    depth_err_list = eval_dict['depth_err_list']
    image_list = eval_dict['image_list']
    gt_image_list = eval_dict['gt_image_list']
    depth_list = eval_dict['depth_list']
    gt_depth_list = eval_dict['gt_depth_list']
    n = len(psnr_list)
    t = data_dict['frame_ids'][0]
    assert all(data_dict['frame_ids'] == t)
    t = unnormalize_fid_fn(t)
    save_path = Path(log_dir) / f"eval/{t}{'_'+surfix if len(surfix) > 0 else ''}.png"
    Path(save_path).parent.mkdir(exist_ok=True, parents=True)
    vis_image_list = []
    for i in range(n):
        image = image_list[i][0] # (3, h, w) [0,1]
        gt_image = gt_image_list[i][0] # (3, h, w) [0, 1]
        psnr_val = psnr_list[i] # float
        depth = depth_list[i][0] # (1, h, w)
        gt_depth = gt_depth_list[i][0] # (1, h, w)
        depth_err = depth_err_list[i]
        image = (image.permute(1,2,0).cpu().detach().numpy() * 255).astype(np.uint8)
        gt_image = (gt_image.permute(1,2,0).cpu().detach().numpy() * 255).astype(np.uint8)
        depth = depth.permute(1,2,0).cpu().detach().numpy()
        gt_depth = gt_depth.permute(1,2,0).cpu().detach().numpy()
        vis_depth = np.concatenate([depth, gt_depth], axis=0)
        vis_depth = (vis_depth - vis_depth.min()) / (vis_depth.max() - vis_depth.min())
        vis_depth = np.concatenate([vis_depth, vis_depth, vis_depth], axis=-1) * 255
        vis_depth = vis_depth.astype(np.uint8)
        image = common_utils.write_text_on_image(image, f"{int(t)}\n psnr={psnr_val:.2f} depth_err={depth_err:.3f}")
        vis_image = np.concatenate([image, gt_image, vis_depth], axis=0)
        vis_image_list.append(vis_image)
    vis_image = np.concatenate(vis_image_list, axis=1)
    common_utils.write_image(vis_image, save_path)
    return

class Runner:
    def track_gaussian_representation(
        self,
        episode_dir: str,
        log_dir: str,
        save_dir: str,
        cano_frame_id: int,
        cam_names: List[str] = ["front", "left_shoulder", "right_shoulder", "overhead"],
        cam_names_eval: List[str] = ["front", "left_shoulder", "right_shoulder", "overhead"],
        num_update_ids: int=10,
        max_iter_cano_gaussian: int = 300,
        num_init_gaussian: int = 25_000,
        max_iter_network: int = 25,
        max_iter_gaussian: int = 25,
        pretrain_ckpt_path: str = None,
        dt: float = 0.050,
        enable_nvtx: bool = False,
    ):
        '''
            python3 tools/run.py \
                track_gaussian_representation \
                --episode_dir=data/reach_single_bouncing_ball/all_variations/episodes/episode0 \
                --save_dir=data/wm_predictions/ \
                --log_dir=./logs/reach_single_bouncing_ball_ep0_20250618/ \
                --cano_frame_id=0 \
                --num_update_ids=60 \
                --max_iter_cano_gaussian=300 \
                --max_iter_network=50 \
                --max_iter_gaussian=200 \
                --cam_names="$(python3 -c 'print(",".join(map(str, range(37))))')" \
                --cam_names_eval=0,8,16,24,32
        '''
        cam_names = [str(itm) for itm in cam_names]
        cam_names_eval = [str(itm) for itm in cam_names_eval]
        # log git commit, branch, diff head to txt file and save into log_dir
        common_utils.log_git_status(Path(log_dir)/"log.txt")
        common_utils.disable_deterministic_algorithms()
        device = torch.device("cuda:0")
        torch.set_float32_matmul_precision('medium')
        metric_logger = metric_utils.MetricLogger(log_dir=log_dir, enable_log=not enable_nvtx)
        # log args
        param_names, _, _, param_dict = inspect.getargvalues(inspect.currentframe())
        param_names.remove('self')
        param_dict = {k: param_dict[k] if not isinstance(param_dict[k], torch.device) else str(param_dict[k]) for k in param_names}
        metric_logger.log('args', param_dict)
        if num_update_ids == -1:
            frame_ids = [int(itm.stem) for itm in Path(episode_dir).glob("front_rgb/*.png")]
            frame_ids = [int(itm) for itm in frame_ids if itm >= cano_frame_id]
            frame_ids = sorted(frame_ids)
        else:
            frame_ids = [cano_frame_id+i for i in range(num_update_ids)]
        data_dict_list = data_utils.read_data(
            episode_dir,
            frame_ids=frame_ids,
            cam_names=cam_names,
            device=device,
            dt=dt,
        )
        data_dict_cano = data_dict_list[0]
        data_dict_update_list = data_dict_list[1:]
        min_fid, max_fid = min(frame_ids), max(frame_ids)
        normalize_fid_fn = lambda fid: fid * dt
        unnormalize_fid_fn = lambda norm_fid: int((norm_fid / dt).round())
        # construct gaussian representation
        gs_dict = gs_utils.construct_init_gaussian(
            data_dict_cano,
            num_gaussian=num_init_gaussian,
        )
        gaussians = gs_utils.train_canonical_gaussian(
            gs_dict,
            data_dict_cano,
            max_iter=max_iter_cano_gaussian,
            device=device,
            densify_grad_threshold=0.002,
            percent_dense=0.4,
            sh_degree=0,
            lambda_rigid=0.0,
            rigid_k=0,
        )
        # gaussians.select_primitives()
        # setup model
        cur_t = data_dict_cano["frame_ids"][0]
        model = FreeGave(
            cano_gaussians=gaussians,
            cano_t=cur_t,
            num_control_nodes=10_000,
            position_lr_init=0.00016,
            position_lr_final=0.0000016,
            position_lr_delay_mult=0.01,
            position_lr_max_steps=30_000,
            lambda_rigid=5.0,
            rigid_k=20,
            feature_lr=0.0025,
            opacity_lr=0.05,
            scaling_lr=0.001,
            rotation_lr=0.001,
            spatial_lr_scale=5,
            control_node_lr=0.001,
            percent_dense=0.01,
            lambda_dssim=0.2,
            lambda_depth=1.0,
            network_ckpt_path=pretrain_ckpt_path,
            device=device,
        ).to(device)
        model.segment_gaussian(data_dict_cano)
        model.init_gaussian_weights()
        # evaluate canonical gs
        output_dict = model.evaluate(
            data_dict_cano,
            deform_tracker=None,
            bool_canonical=True,
            cam_names_eval=cam_names_eval,
            metric_logger=metric_logger,
        )
        metric_logger.log('psnr_cano', output_dict['psnr_list'])
        metric_logger.log('derr_cano', output_dict['depth_err_list'])
        metric_logger.log('num_gaussian', model.num_gaussian)
        visualize_evaluation_result(
            output_dict,
            data_dict_cano,
            log_dir,
            surfix=f"cano_{unnormalize_fid_fn(cur_t)}",
            unnormalize_fid_fn=unnormalize_fid_fn,
        )
        # incremental training
        model.update_control_node()
        num_samples = 3

        # Warmup: 预热 CUDA kernels 和 cuDNN 算法选择
        # 避免第一帧因 JIT 编译和算法选择导致的延迟
        print("[Warmup] Running warmup iterations...")
        warmup_data = data_dict_update_list[0]
        cur_t = warmup_data["frame_ids"][0]
        warmup_network_steps = 3
        warmup_gaussian_steps = 2
        # 预热 network step (前几次会触发 JIT 编译和 cuDNN benchmark)
        for _ in range(warmup_network_steps):
            output_dict = model.train_network_one_step(warmup_data, num_samples=num_samples, idx_iter=_)
        # 预热 gaussian step
        for _ in range(warmup_gaussian_steps):
            _ = model.train_gaussian_one_step(
                warmup_data,
                dxyz_nograd=output_dict['dxyz'].detach(),
                drot_nograd=output_dict['drot'].detach(),
                num_samples=num_samples,
            )
        
        # 预热 evaluate
        output_dict = model.transform_gaussian_to(
            t=cur_t,
            dxyz=output_dict['dxyz'],
            drot=output_dict['drot'],
            dxyz_node=output_dict['dxyz_node'],
            drot_node=output_dict['drot_node'],
            eepose=warmup_data["eepose"],
            openness=warmup_data["openness"],
        )
        # eval current & future data
        deform_tracker = {
            "network_t": model.network_t.clone(),
            "dxyz": model.dxyz.clone(),
            "drot": model.drot.clone(),
            "dxyz_node": model.dxyz_node.clone(),
            "drot_node": model.drot_node.clone(),
            "eepose": model.eepose.clone(),
            "openness": model.openness.clone(),
        }
        # select next obs
        warmup_evaluate_steps = 10
        num_cam = len(cam_names)
        for i in range(warmup_evaluate_steps):
            data_dict_ = {
                "frame_ids": torch.ones(num_cam, device=device) * (cur_t + dt * (i+1)),
                "views": warmup_data["views"],
                "viewmats": warmup_data["viewmats"],
                "Ks": warmup_data["Ks"],
                "image_height": warmup_data["image_height"],
                "image_width": warmup_data["image_width"],
                "cam_names": cam_names_eval,
                "dt": torch.ones(num_cam, device=device) * (dt),
            }
            tar_t = data_dict_["frame_ids"][0]
            output_dict = model.evaluate(
                data_dict_,
                deform_tracker=deform_tracker,
                bool_canonical=False,
                cam_names_eval=cam_names_eval,
                metric_logger=None,
            )
            deform_tracker.update({
                "network_t": output_dict["network_t"],
                "dxyz": output_dict["dxyz"],
                "drot": output_dict["drot"],
                "dxyz_node": output_dict["dxyz_node"],
                "drot_node": output_dict["drot_node"],
                "eepose": output_dict["eepose"],
                "openness": output_dict["openness"],
            })
        # 再预热一次 train_network_one_step
        for _ in range(warmup_network_steps):
            output_dict = model.train_network_one_step(warmup_data, num_samples=num_samples, idx_iter=_)

        torch.cuda.synchronize()
        print("[Warmup] Done.")

        for i, data_dict in tqdm(enumerate(data_dict_update_list), total=len(data_dict_update_list)):
            cur_t = data_dict["frame_ids"][0]
            metric_logger.tik('increment')
            if enable_nvtx:
                torch.cuda.cudart().cudaProfilerStart()
                nvtx.range_push(f"frame_{i}_train")
                torch.cuda.nvtx.range_push("train_network_one_step")
            for step in range(max_iter_network):
                output_dict = model.train_network_one_step(
                    data_dict,
                    num_samples=num_samples,
                    idx_iter=step,
                )
            if enable_nvtx:
                torch.cuda.nvtx.range_pop()
                torch.cuda.nvtx.range_push("train_gaussian_one_step")
            # update gaussian
            # metric_logger.tik('increment_gaussian')
            for step in range(max_iter_gaussian):
                gs_output_dict = model.train_gaussian_one_step(
                    data_dict,
                    dxyz_nograd=output_dict['dxyz'].detach(),
                    drot_nograd=output_dict['drot'].detach(),
                    num_samples=num_samples,
                )
            if enable_nvtx:
                torch.cuda.nvtx.range_pop()
                nvtx.range_pop()    
                torch.cuda.cudart().cudaProfilerStop()
            metric_logger.tok('increment')
            output_dict = model.transform_gaussian_to(
                t=cur_t,
                dxyz=output_dict['dxyz'],
                drot=output_dict['drot'],
                dxyz_node=output_dict['dxyz_node'],
                drot_node=output_dict['drot_node'],
                eepose=data_dict["eepose"],
                openness=data_dict["openness"],
            )
            # eval current & future data
            deform_tracker = {
                "network_t": model.network_t.clone(),
                "dxyz": model.dxyz.clone(),
                "drot": model.drot.clone(),
                "dxyz_node": model.dxyz_node.clone(),
                "drot_node": model.drot_node.clone(),
                "eepose": model.eepose.clone(),
                "openness": model.openness.clone(),
            }
            common_utils.write_pkl(data_dict, Path(log_dir) / f"data_dict_cur_t{cur_t:.3f}.pkl")
            # render velmap and save as npz
            data_dict_ = {
                "frame_ids": torch.ones(num_cam, device=device) * (cur_t),
                "views": data_dict_cano["views"],
                "viewmats": data_dict_cano["viewmats"],
                "Ks": data_dict_cano["Ks"],
                "image_height": data_dict_cano["image_height"],
                "image_width": data_dict_cano["image_width"],
                "cam_names": cam_names_eval,
                "dt": torch.ones(num_cam, device=device) * (dt),
            }
            tar_t = data_dict_["frame_ids"][0]
            output_dict = model.evaluate(
                data_dict_,
                deform_tracker=deform_tracker,
                bool_canonical=False,
                cam_names_eval=cam_names_eval,
                metric_logger=metric_logger,
            )
            save_dict = {
                "velmap_pc": output_dict['velmap_pc'].cpu().numpy(),
            }
            task = Path(episode_dir).parents[2].name
            episode = Path(episode_dir).name
            save_dir_ = Path(save_dir) / f'{task}/all_variations/episodes/{episode}'
            Path(save_dir_).mkdir(parents=True, exist_ok=True)
            save_name = get_vmap_dict_save_name(cur_t, tar_t, unnormalize_fid_fn)
            common_utils.write_npz(
                save_dict,
                Path(save_dir_) / save_name,
            )

            # render future image and depth and save as npz
            image_list, depth_list = [], []
            # select next obs
            num_future_obs = 1
            num_future_downsample_factor = 10
            select_rel_timesteps = torch.tensor([
                (itm+1)* num_future_downsample_factor * dt
                for itm in range(num_future_obs)], device=device
            )
            num_cam = len(cam_names)
            for i in range(num_future_obs * num_future_downsample_factor):
                data_dict_ = {
                    "frame_ids": torch.ones(num_cam, device=device) * (cur_t + dt * (i+1)),
                    "views": data_dict_cano["views"],
                    "viewmats": data_dict_cano["viewmats"],
                    "Ks": data_dict_cano["Ks"],
                    "image_height": data_dict_cano["image_height"],
                    "image_width": data_dict_cano["image_width"],
                    "cam_names": cam_names_eval,
                    "dt": torch.ones(num_cam, device=device) * (dt),
                }
                tar_t = data_dict_["frame_ids"][0]
                output_dict = model.evaluate(
                    data_dict_,
                    deform_tracker=deform_tracker,
                    bool_canonical=False,
                    cam_names_eval=cam_names_eval,
                    metric_logger=metric_logger,
                )
                deform_tracker.update({
                    "network_t": output_dict["network_t"],
                    "dxyz": output_dict["dxyz"],
                    "drot": output_dict["drot"],
                    "dxyz_node": output_dict["dxyz_node"],
                    "drot_node": output_dict["drot_node"],
                    "eepose": output_dict["eepose"],
                    "openness": output_dict["openness"],
                })
                image_list.append(output_dict["image_list"])
                depth_list.append(output_dict["depth_list"])
                rel_timesteps = ((tar_t - cur_t) - select_rel_timesteps).abs().min()
                if rel_timesteps < 1e-3:
                    # save eval_dict as pkl
                    save_dict = {
                        "current_time": cur_t.cpu().numpy(),
                        "target_time": tar_t.cpu().numpy(),
                        "camera_name_list": np.array(data_dict_["cam_names"]),
                        "image": torch.stack(output_dict["image_list"], dim=0).cpu().numpy(),
                        "depth_m": torch.stack(output_dict["depth_list"], dim=0).cpu().numpy(),
                        "eepose": output_dict["eepose"].cpu().numpy(),
                        "openness": output_dict["openness"].cpu().numpy(),
                    }
                    # post processing: image [0-1] fp32 -> image [0-255] uint8
                    save_dict["image"] = common_utils.encode_image_from_float_to_uint8(
                        save_dict["image"]
                    )
                    # post processing: depth_m [near-far] fp32 -> depth [0-255] uint8
                    depth = []
                    for cam_idx, cam_name in enumerate(data_dict_["cam_names"]):
                        cam_param = data_dict_["views"][cam_idx]
                        depth_ = common_utils.encode_depth_from_float_to_uint8(
                            depth=save_dict["depth_m"][cam_idx,0,0],
                            bool_metric=True,
                            near=cam_param['znear'],
                            far=cam_param['zfar'],
                        )
                        depth.append(depth_)
                    depth = np.stack(depth, axis=0).astype(np.uint8)
                    save_dict['depth'] = einops.rearrange(depth, 'ncam h w c -> ncam 1 c h w')
                    del save_dict["depth_m"]
                    save_name = get_eval_dict_save_name(cur_t, tar_t, unnormalize_fid_fn)
                    save_name = save_name.replace('.pkl', '.npz')
                    common_utils.write_npz(
                        save_dict,
                        Path(save_dir_) / save_name,
                    )
            eval_dict = {
                "image_list": image_list,
                "depth_list": depth_list,
            }
            common_utils.write_pkl(eval_dict, Path(log_dir) / f"eval_dict_cur_t{cur_t:.3f}.pkl")
        
        model.save_ckpt(Path(log_dir)/ f"freegave.ckpt")
        metric_logger.save(Path(log_dir)/ f"metric_dict.json")
        common_utils.write_txt(Path(save_dir_)/ ".success", [])
        return

if __name__ == "__main__":
    fire.Fire(Runner)