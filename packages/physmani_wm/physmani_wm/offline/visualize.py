import re
import fire
from PIL import Image
from pathlib import Path
from ngv_utils import common_utils
import numpy as np
from matplotlib import pyplot as plt
from ngv_utils import metric_utils
import torch
import einops

def get_time_dict(metric_dict):
    avr_time_dict, times_dict = {}, {}
    for k in [
        'time_warmup', 'time_warmup_gaussian',
        'time_increment', 'time_increment_gaussian',
        'time_extropolate', 'time_render',
    ]:
        avr_time = np.mean(metric_dict[k]) \
            if k in metric_dict else 0.0
        times = len(metric_dict[k]) if k in metric_dict else 0.0
        avr_time_dict[f'avr_{k}'] = avr_time
        times_dict[f'times_{k}'] = times
    return {**avr_time_dict, **times_dict}

class Runner:
    def visualize_world_model_update(
        self,
        log_dir: str,
        num_cam: int=4,
        num_future_frames: int=10,
    ) -> None:
        '''
        python tools/visualize.py visualize_world_model_update logs/exp_reach_single_bouncing_ball_ep0_1010_20250718_005dt_dev/
        '''
        # get step list (small step)
        step_list = sorted([float(itm.stem.split('_')[-1][1:6])
            for itm in Path(log_dir).glob('data_dict_cur_t*.pkl')])
        step_list = [itm for itm in step_list]
        # get gt_obs
        gt_images_list, gt_depths_list = [], []
        for step in step_list:
            gt_data_dict = common_utils.read_pkl(
                str(Path(log_dir) / f"data_dict_cur_t{step:.3f}.pkl")
            )
            gt_images_list.append(gt_data_dict['images'].cpu())
            gt_depths_list.append(gt_data_dict['depths'].cpu())
            del gt_data_dict
        # torch.Size([nframe, ncam, 3, 256, 256]) 
        gt_images_list = torch.stack(gt_images_list, axis=0)
        # torch.Size([nframe, ncam, 1, 256, 256]) 
        gt_depths_list = torch.stack(gt_depths_list, axis=0)
        # get pred_future
        pred_images_list, pred_depths_list = [], []
        for step in step_list:
            pred_future_data_dict = common_utils.read_pkl(
                str(Path(log_dir) / f"eval_dict_cur_t{step:.3f}.pkl")
            )
            pred_future_image_list = pred_future_data_dict['image_list']
            pred_future_depth_list = pred_future_data_dict['depth_list']
            image_list, depth_list = [], []
            for i in range(num_future_frames):
                print(f"loading pred_results: cur_t: {step}, tar_step: {i}")
                image = torch.cat([pred_future_image_list[i][j].cpu() for j in range(num_cam)], dim=0)
                depth = torch.cat([pred_future_depth_list[i][j].cpu() for j in range(num_cam)], dim=0)
                image_list.append(image)
                depth_list.append(depth)
            del pred_future_image_list, pred_future_depth_list
            est_future_images = torch.stack(image_list, axis=0)
            est_future_depths = torch.stack(depth_list, axis=0)
            pred_images_list.append(est_future_images)
            pred_depths_list.append(est_future_depths)
        # torch.Size([nframe, nfuture_frames, ncam, 3, 256, 256]) 
        pred_images_list = torch.stack(pred_images_list, axis=0)
        # torch.Size([nframe, nfuture_frames, ncam, 1, 256, 256]) 
        pred_depths_list = torch.stack(pred_depths_list, axis=0)
        (Path(log_dir)/'analysis').mkdir(exist_ok=True, parents=True)
        plt_step_list, plt_psnr_list, plt_derr_list = [], [], []
        for i, step in enumerate(step_list):
            print(f"processing step: {step}")
            gt_future_images_ = gt_images_list[i+1: min(i+1+num_future_frames, len(gt_images_list))]
            gt_future_depths_ = gt_depths_list[i+1: min(i+1+num_future_frames, len(gt_depths_list))]
            # [T, ncam, 3, 256, 256]
            est_future_images_ = pred_images_list[i][:len(gt_future_images_)]
            # [T, ncam, 1, 256, 256]
            est_future_depths_ = pred_depths_list[i][:len(gt_future_depths_)]
            psnr_list, derr_list, image_list = [], [], []
            for j in range(len(gt_future_images_)):
                psnr = metric_utils.compute_psnr_ts(est_future_images_[j], gt_future_images_[j])
                derr = metric_utils.compute_l2error_ts(est_future_depths_[j], gt_future_depths_[j])
                vis_est_future_images = einops.rearrange(
                    est_future_images_[j], 'ncam c h w -> h (ncam w) c')
                vis_est_future_depths = einops.rearrange(
                    est_future_depths_[j], 'ncam c h w -> h (ncam w) c')
                vis_gt_future_images = einops.rearrange(
                    gt_future_images_[j], 'ncam c h w -> h (ncam w) c')
                vis_gt_future_depths = einops.rearrange(
                    gt_future_depths_[j], 'ncam c h w -> h (ncam w) c')
                vis_image = torch.cat([vis_est_future_images, vis_gt_future_images], axis=0)
                vis_depth = torch.cat([vis_est_future_depths, vis_gt_future_depths], axis=0)
                vis_depth = (vis_depth - vis_depth.min()) / (vis_depth.max() - vis_depth.min())
                vis_image = (vis_image * 255).cpu().numpy().astype(np.uint8)
                vis_depth = (vis_depth * 255).repeat(1,1,3).cpu().numpy().astype(np.uint8)
                # PIL resize image to 512 x 256
                vis_image = np.concatenate([vis_image, vis_depth], axis=0)
                vis_image = Image.fromarray(vis_image)
                vis_image = vis_image.resize((512, 512))
                vis_image = np.array(vis_image)
                image_list.append(vis_image)
                psnr_list.extend(psnr.tolist())
                derr_list.extend(derr.tolist())
            if len(psnr_list) == 0:
                continue
            psnr = np.array(psnr_list).mean()
            derr = np.array(derr_list).mean()
            plt_psnr_list.append(psnr)
            plt_derr_list.append(derr)
            plt_step_list.append(step)
            common_utils.write_gif(image_list, Path(log_dir) / f"analysis/world_model_update_{step:.3f}.gif")
        fig, axs = plt.subplots(3, 1, figsize=(20, 20))

        # 绘制 PSNR 值
        axs[0].plot(plt_step_list, plt_psnr_list, marker='o', label=Path(log_dir).name)
        axs[0].set_title(f'PSNR over future frames, num_extra.={num_future_frames}')
        axs[0].set_xlabel('Frame ID')
        axs[0].set_ylabel('PSNR')
        axs[0].legend()
        axs[0].grid(True)
        # 绘制 DERR 值
        axs[1].plot(plt_step_list, plt_derr_list, marker='o', label=Path(log_dir).name)
        axs[1].set_title(f'Depth Error (l2) over future frames, num_extra.={num_future_frames}')
        axs[1].set_xlabel('Frame ID')
        axs[1].set_ylabel('Depth Error')
        axs[1].legend()
        axs[1].grid(True)

        metric_dict = common_utils.read_json(Path(log_dir) / 'metric_dict.json')
        time_dict = get_time_dict(metric_dict)
        str_list = [f'Comparison of Metrics: \n']
        str_list.append(f'Label: {Path(log_dir).parent.name}')
        for k in [
            'time_warmup', 'time_warmup_gaussian',
            'time_increment', 'time_increment_gaussian',
            'time_extropolate', 'time_render',
        ]:
            str_list.append(f"{k}: {time_dict[f'avr_{k}']:.3f} s x {time_dict[f'times_{k}']},")
        str_list.append("\n")

        textstr = ' '.join(str_list)
        axs[2].axis('off')  # 关闭轴以便显示文本
        axs[2].text(
            0.5, 0.5,
            textstr,
            fontsize=12,
            ha='center',
            va='center',
            wrap=True,
        )
        plt.tight_layout()  # 调整布局以防止重叠
        fig.savefig(f"{log_dir}/analysis/world_model_update_{num_future_frames}.png", dpi=100)
        common_utils.write_pkl(
            {
                "psnr_list": plt_psnr_list,
                "derr_list": plt_derr_list,
                "step_list": plt_step_list,
            },
            str(Path(log_dir) / f"analysis/world_model_update_{num_future_frames}.pkl"),
        )
        return

if __name__ == "__main__":
    fire.Fire(Runner)