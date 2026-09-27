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

def get_metric_list(metric_dict, num_extrapolate, key_word):
    frame_id_list = [
        k for k in metric_dict
        if key_word in k and key_word != k
    ]
    frame_id_list = list(set([
        float(re.search(key_word+r"([\d.]+)_([\d.]+)", k).group(1))
        for k in frame_id_list
    ]))
    psnr_list = []
    for frame_id in frame_id_list:
        psnr_list_ = []
        tar_frame_id_list = []
        for k, v in metric_dict.items():
            if f"{key_word}{frame_id}" not in k:
                # no cano frame
                continue
            tar_frame_id = re.search(key_word+r"([\d.]+)_([\d.]+)", k).group(2)
            if float(frame_id) == float(tar_frame_id):
                # no current frame
                continue
            if (num_extrapolate is not None) and \
                (float(tar_frame_id) > float(frame_id) + num_extrapolate):
                # no future out of num_extrapolate frames
                continue
            v_arr = np.array(v)
            assert v_arr.flatten().shape[0] == 4
            psnr_list_.append(v_arr.flatten()[-1])
            tar_frame_id_list.append(tar_frame_id)
        print(f"compute {key_word} for frame_id={frame_id} with {tar_frame_id_list}")
        psnr_list.append(np.mean(psnr_list_))
    return psnr_list, frame_id_list

def get_psnr_list(metric_dict, num_extrapolate):
    return get_metric_list(metric_dict, num_extrapolate, key_word="psnr_cano")

def get_derr_list(metric_dict, num_extrapolate):
    return get_metric_list(metric_dict, num_extrapolate, key_word="derr_cano")

def get_training_curve_list(metric_dict, key_word):
    key_list = [
        k for k in metric_dict
        if key_word in k
    ]
    iter_list, val_list = [], []
    for key in key_list:
        iter = float(re.search(key_word+r"_([\d.]+)", key).group(1))
        val = metric_dict[key][0]
        iter_list.append(iter)
        val_list.append(val)
    return val_list, iter_list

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

    def analyze_metric(
        self,
        metric_json: str,
        num_extrapolate: int = None,
    ):
        '''
        python3 tools/visualize.py analyze_metric \
            --metric_json=logs/exp_reach_single_bouncing_ball_ep0_1010_20250718_005dt/metric_dict.json \
            --num_extrapolate=10
        '''
        # load metric_json
        metric_dict = common_utils.read_json(metric_json)
        args = metric_dict['args'][0]
        log_dir = args['log_dir']
        # compute psnr and plot
        print(f"psnr cano: {np.mean(metric_dict['psnr_cano']):.3f}")

        time_dict = get_time_dict(metric_dict)
        psnr_list, frame_id_list = get_psnr_list(metric_dict, num_extrapolate)
        derr_list, frame_id_list = get_derr_list(metric_dict, num_extrapolate)
        network_loss_list, network_loss_iter_list = get_training_curve_list(metric_dict, "network_loss")
        gaussian_loss_list, gaussian_loss_iter_list = get_training_curve_list(metric_dict, "gaussian_loss")
        network_vel_lr_list, network_vel_lr_iter_list = get_training_curve_list(metric_dict, "network_vel_lr")
        network_deform_lr_list, network_deform_lr_iter_list = get_training_curve_list(metric_dict, "network_deform_lr")
        gaussian_xyz_lr_list, gaussian_xyz_lr_iter_list = get_training_curve_list(metric_dict, "gaussian_xyz_lr")
        # plot PSNR values
        # 创建图形和子图
        fig, axs = plt.subplots(6, 1, figsize=(20, 20))

        # 绘制 PSNR 值
        axs[0].plot(frame_id_list, psnr_list, marker='o', label=Path(metric_json).parent.name)
        axs[0].set_title(f'PSNR over future frames, num_extra.={num_extrapolate}')
        axs[0].set_xlabel('Frame ID')
        axs[0].set_ylabel('PSNR')
        axs[0].legend()
        axs[0].grid(True)

        axs[1].plot(frame_id_list, derr_list, marker='o', label=Path(metric_json).parent.name)
        axs[1].set_title(f'Depth Error (l2) over future frames, num_extra.={num_extrapolate}')
        axs[1].set_xlabel('Frame ID')
        axs[1].set_ylabel('Depth Error')
        axs[1].legend()
        axs[1].grid(True)
        # TODO: draw network_loss_list, gaussian_loss_list, network_vel_lr_list, network_deform_lr_list, gaussian_xyz_lr_list
        # in 5 more subplots, each x axis is the corresponding *_iter_list.

        # Plot Network Loss
        axs[2].plot(network_loss_iter_list, network_loss_list, marker='o', label='Network Loss')
        axs[2].set_title('Network Loss over Iterations')
        axs[2].set_xlabel('Iterations')
        axs[2].set_ylabel('Network Loss')
        axs[2].legend()
        axs[2].grid(True)

        # Plot Gaussian Loss
        axs[3].plot(gaussian_loss_iter_list, gaussian_loss_list, marker='o', label='Gaussian Loss')
        axs[3].set_title('Gaussian Loss over Iterations')
        axs[3].set_xlabel('Iterations')
        axs[3].set_ylabel('Gaussian Loss')
        axs[3].legend()
        axs[3].grid(True)

        # Plot Learning Rates
        axs[4].plot(network_vel_lr_iter_list, network_vel_lr_list, marker='o', label='Network Velocity LR')
        axs[4].plot(network_deform_lr_iter_list, network_deform_lr_list, marker='o', label='Network Deform LR')
        axs[4].plot(gaussian_xyz_lr_iter_list, gaussian_xyz_lr_list, marker='o', label='Gaussian XYZ LR')
        axs[4].set_title('Learning Rates over Iterations')
        axs[4].set_xlabel('Iterations')
        axs[4].set_ylabel('Learning Rate')
        axs[4].legend()
        axs[4].grid(True)

        # 添加文本信息到第二个子图
        axs[5].axis('off')  # 关闭轴以便显示文本
        str_list = [f'Comparison of Metrics: \n']
        
        str_list.append(f'Label: {Path(metric_json).parent.name}')
        for k in [
            'time_warmup', 'time_warmup_gaussian',
            'time_increment', 'time_increment_gaussian',
            'time_extropolate', 'time_render',
        ]:
            str_list.append(f"{k}: {time_dict[f'avr_{k}']:.3f} s x {time_dict[f'times_{k}']},")
        str_list.append("\n")

        textstr = ' '.join(str_list)

        axs[2].text(
            0.5, 0.5,
            textstr,
            fontsize=12,
            ha='center',
            va='center',
            wrap=True,
        )
        save_path = Path(log_dir) / "compare_plot.png"
        plt.tight_layout()  # 调整布局以防止重叠
        plt.savefig(save_path)
        print(f"PSNR plot saved successfully at: {save_path}")

        # generate visualization gif
        for frame_id in frame_id_list:
            if float(frame_id) < args['cano_frame_id'] + args.get('num_warmup_ids', 0):
                stage = 'warmup'
            else:
                stage = 'increment'
            image_list_pattern = Path(log_dir)/'eval'/f'*_{stage}_{frame_id}.png'
            image_files = list(image_list_pattern.parent.glob(image_list_pattern.name))
            image_files = sorted(image_files, key=lambda x: float(x.stem.split('_')[0]))
            if num_extrapolate is not None:
                image_files = [
                    itm for itm in image_files
                    if float(itm.stem.split('_')[0]) <= float(frame_id) + num_extrapolate
                    # only future frames
                ]
            # Open images
            images = [Image.open(img_file) for img_file in image_files]
            # Save as GIF
            save_path = Path(log_dir) / f"{stage}_{frame_id}.gif"
            images[0].save(
                save_path,
                save_all=True,
                append_images=images[1:],
                duration=100, # (ms)
                loop=0,
                format="GIF",
            )
            print(f"Vis gif plot saved successfully at: {save_path}")
        return
    
    def compare_psnr_plots(
            self,
            num_extrapolate,
            save_dir,
            metric_jsons_str,
    ):
        '''
        python3 tools/visualize.py compare_psnr_plots \
            --num_extrapolate=10 \
            --save_dir=./ \
            --metric_jsons_str "\
            logs/gen_data_train_reach_single_moving_target_on_the_table_ep0_baseline/metric_dict.json;\
            logs/gen_data_train_reach_single_moving_target_on_the_table_ep0_baseline/metric_dict.json"
        '''
        metric_jsons = [itm.strip() for itm in metric_jsons_str.split(';')]
        psnr_lists = []
        derr_lists = []
        frame_id_lists = []
        time_dicts = []

        # 读取每个 metric_json 文件并处理
        for metric_json in metric_jsons:
            metric_dict = common_utils.read_json(metric_json)
            # psnr_list, frame_id_list = get_psnr_list(metric_dict, num_extrapolate)
            # derr_list, frame_id_list = get_derr_list(metric_dict, num_extrapolate)
            time_dict = get_time_dict(metric_dict)
            analysis_pkl_path = Path(metric_json).parent / "analysis" / f"world_model_update_{num_extrapolate}.pkl"
            pkl_dict = common_utils.read_pkl(str(analysis_pkl_path))
            psnr_list = pkl_dict["psnr_list"]
            derr_list = pkl_dict["derr_list"]
            frame_id_list = pkl_dict["step_list"]
            
            psnr_lists.append(psnr_list)
            derr_lists.append(derr_list)
            frame_id_lists.append(frame_id_list)
            time_dicts.append(time_dict)

        # 创建图形和子图
        fig, axs = plt.subplots(3, 1, figsize=(20, 10))

        # 绘制 PSNR 值
        for i, psnr_list in enumerate(psnr_lists):
            axs[0].plot(frame_id_lists[i], psnr_list, marker='o', label=Path(metric_jsons[i]).parent.name)
        for i, derr_list in enumerate(derr_lists):
            axs[1].plot(frame_id_lists[i], derr_list, marker='o', label=Path(metric_jsons[i]).parent.name)
        
        axs[0].set_title(f'PSNR over future frames, num_extra.={num_extrapolate}')
        axs[0].set_xlabel('Frame ID')
        axs[0].set_ylabel('PSNR')
        axs[0].legend()
        axs[0].grid(True)

        axs[1].set_title(f'Depth Error (l2) over future frames, num_extra.={num_extrapolate}')
        axs[1].set_xlabel('Frame ID')
        axs[1].set_ylabel('Depth Error')
        axs[1].legend()
        axs[1].grid(True)

        # 添加文本信息到第二个子图
        axs[2].axis('off')  # 关闭轴以便显示文本
        str_list = [f'Comparison of Metrics: \n']
        
        for i, time_dict in enumerate(time_dicts):
            str_list.append(f'Label {i + 1}: {Path(metric_jsons[i]).parent.name}')
            for k in [
                'time_warmup', 'time_warmup_gaussian',
                'time_increment', 'time_increment_gaussian',
                'time_extropolate', 'time_render',
            ]:
                str_list.append(f"{k}: {time_dict[f'avr_{k}']:.3f} s x {time_dict[f'times_{k}']},")
            str_list.append("\n")

        textstr = ' '.join(str_list)

        axs[2].text(
            0.5, 0.5,
            textstr,
            fontsize=12,
            ha='center',
            va='center',
            wrap=True,
        )

        # 保存图形
        save_path = Path(save_dir) / "compare_plot.png"
        plt.tight_layout()  # 调整布局以防止重叠
        plt.savefig(save_path)
        print(f"PSNR plot saved successfully at: {save_path}")

if __name__ == "__main__":
    fire.Fire(Runner)