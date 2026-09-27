"""Online world model wrapper."""

from pathlib import Path
from typing import Dict, List, Optional

import torch

from physmani_bench.env import (
    convert_cam_param_to_gs_format,
    get_cam_param,
    get_cam_param_from_pkl,
    normalize_rgb,
)
from physmani_wm import gs_utils
from physmani_bench.logger import BenchmarkLogger

class WorldModel:

    def __init__(
        self,
        logger: BenchmarkLogger,
        device: torch.device,
        episode_dir: Path,
        cam_names: List[str],
        # initialization
        num_init_gaussian: int = 25_000,
        max_iter_cano_gaussian: int = 3500,
        # update
        max_iter_gaussian: int = 10,
        max_iter_network: int = 10,
        num_future_frames: int = 30,
        bool_mask: bool = False,
        bool_wm_predict_velmappc: bool = False,
    ):
        '''
        Args:
            logger: (BenchmarkLogger)
            device: (torch.device)
            episode_dir: (Path)
            cam_names: (List[str])
            num_init_gaussian: (int)
            max_iter_cano_gaussian: (int)
            max_iter_gaussian: (int)
            max_iter_network: (int)
            num_future_frames: (int)
            bool_mask: (bool)
        '''
        self.num_future_frames = num_future_frames
        self.bool_mask = bool_mask
        self.bool_wm_predict_velmappc = bool_wm_predict_velmappc
        self.logger = logger
        self._model = None
        # initialization
        self.num_init_gaussian = num_init_gaussian
        self.max_iter_cano_gaussian = max_iter_cano_gaussian
        # update
        self.max_iter_gaussian = max_iter_gaussian
        self.max_iter_network = max_iter_network
        self.device = device
        self._cam_names = cam_names
        self._views_dict = self.get_cam_views(episode_dir, cam_names)

        assert not bool_mask, "Error: mask is not yet supported."

    def get_cam_views(self, episode_dir: Path, cam_names: List[str]) -> List[Dict]:
        '''
        Args:
            episode_dir: (Path) use frame_id 0 camera parameters
            cam_names: (List[str])
        Return:
            views: (List[Dict])
        '''
        frame_id = 0
        device = self.device
        views_dict = {}
        views = []
        for cam_name in cam_names:
            if cam_name in [
                "front", "left_shoulder", "right_shoulder", "overhead", "wrist"]:
                # fixed view camera
                low_dim_obs_path = Path(episode_dir) / "low_dim_obs.pkl"
                cam_param_dict = get_cam_param(str(low_dim_obs_path), cam_name, frame_id)
                view_dict = convert_cam_param_to_gs_format(cam_param_dict, device=device)
            elif cam_name.isdigit():
                # new view camera
                pose_path = Path(episode_dir) / f"nerf_data/{frame_id}/poses/{cam_name}.pkl"
                cam_param_dict = get_cam_param_from_pkl(str(pose_path))
                view_dict = convert_cam_param_to_gs_format(cam_param_dict, device=device)
            else:
                err_msg = f"Error: Cannot recognize cam_name={cam_name}"
                raise RuntimeError(err_msg)
            view_dict.update({"cam_name": cam_name})
            views.append(view_dict)
        views_dict['views'] = views
        # viewmats
        views_dict['viewmats'] = torch.stack([v["world_view_transform"].T for v in views], dim=0)  # (M, 4, 4)
        views_dict['Ks'] = torch.stack([v["K"] for v in views], dim=0)  # (M, 3, 3)
        views_dict['image_height'] = views[0]["image_height"]
        views_dict['image_width'] = views[0]["image_width"]
        return views_dict
    
    @property
    def num_cam(self) -> int:
        return len(self._views_dict["views"])

    def init(
        self,
        rgb: torch.Tensor,
        pcd: torch.Tensor,
        depth: torch.Tensor,
        gripper: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        ) -> None:
        '''
        Args:
            rgb [1, num_cam, 3, H, W] (range [-1,1])
            pcd [1, num_cam, 3, H, W]
            depth [1,num_cam, 1, H, W] (metric in meters)
            gripper [1, 8]
            mask [1, num_cam, 3, H, W] (range [0-1]), default = None
        Note:
            - init gaussian from pcd
            - optimize gaussian with rgb, depth
            - rendering mask is not yet supported
        '''
        device = self.device
        num_init_gaussian = self.num_init_gaussian
        max_iter_cano_gaussian = self.max_iter_cano_gaussian
        gripper = gripper[0]
        gripper[3:7] = gs_utils.normalize_quaternion(gripper[3:7])
        data_dict_cano = {
            "images": normalize_rgb(rgb[0]),
            "pcds": pcd[0],
            "depths": depth[0],
            "masks": mask[0] * 255 if mask is not None else None,
            "views": self._views_dict["views"],
            "cam_names": self._cam_names,
            "frame_ids": torch.zeros(self.num_cam, device=device),
            "viewmats": self._views_dict["viewmats"],
            "Ks": self._views_dict["Ks"],
            "image_height": self._views_dict["image_height"],
            "image_width": self._views_dict["image_width"],
            "dt": torch.ones(self.num_cam, device=device) * 0.05,
            "eepose": gripper[:7],
            "openness": gripper[7:],
        }
        for k, v in data_dict_cano.items():
            if isinstance(v, torch.Tensor):
                data_dict_cano[k] = v.to(device)
        gs_dict = gs_utils.construct_init_gaussian(
            data_dict_cano, num_gaussian=num_init_gaussian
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
        cur_t = data_dict_cano["frame_ids"][0]
        from physmani_wm.freegave import FreeGave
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
        ).to(device)
        model.segment_gaussian(data_dict_cano)
        model.init_gaussian_weights()
        model.update_control_node()
        self._model = model
        self.warmup_model(model, data_dict_cano)
        # self.logger.log_world_model_init(
        #     data_dict_cano=data_dict_cano,
        #     model=model,
        # )
        return
    
    def warmup_model(self, model, data_dict_cano):
        # Warmup: 预热 CUDA kernels 和 cuDNN 算法选择
        # 避免第一帧因 JIT 编译和算法选择导致的延迟
        device = self.device
        num_samples = 3
        print("[Warmup] Running warmup iterations...")
        warmup_data = data_dict_cano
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
        cam_names = self._cam_names
        cam_names_eval = self._cam_names
        dt = 0.05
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
        return

    def update(
        self,
        rgb: torch.Tensor,
        pcd: torch.Tensor,
        last_t: float,
        cur_t: float,
        depth: torch.Tensor,
        mask: Optional[torch.Tensor] = None,
        gripper: torch.Tensor = None,
        num_samples: int = 3,
    ) -> None:
        '''
        Args:
            rgb [num_cam, 3, H, W] (range [0-1])
            pcd [num_cam, 3, H, W]
            last_t: (float)
            cur_t: (float)
            depth [num_cam, 1, H, W] (metric in meters), default = None
            mask [num_cam, 3, H, W] (range [0-1]), default = None
            gripper [8,]
        '''
        assert self._model is not None, "Error: World model is not initialized."
        max_iter_network = self.max_iter_network
        max_iter_gaussian = self.max_iter_gaussian
        device = self.device
        assert len(gripper.shape) == 1
        assert gripper.shape[0] == 8
        gripper[3:7] = gs_utils.normalize_quaternion(gripper[3:7])
        data_dict = {
            "images": normalize_rgb(rgb[0]),
            "pcds": pcd[0],
            "depths": depth[0],
            "masks": mask[0] * 255 if mask is not None else None,
            "views": self._views_dict["views"],
            "frame_ids": torch.ones(self.num_cam, device=device) * cur_t,
            "cam_names": self._cam_names,
            "dt": torch.ones(self.num_cam, device=device) * (cur_t - last_t),
            "eepose": gripper[:7],
            "openness": gripper[7:],
        }
        # Stack viewmats and Ks from views for batched rendering
        data_dict['viewmats'] = self._views_dict["viewmats"]
        data_dict['Ks'] = self._views_dict["Ks"]
        data_dict['image_height'] = self._views_dict["image_height"]
        data_dict['image_width'] = self._views_dict["image_width"]
        for k, v in data_dict.items():
            if isinstance(v, torch.Tensor):
                data_dict[k] = v.to(device)
        
        for idx_iter in range(max_iter_network):
            output_dict = self._model.train_network_one_step(
                data_dict,
                num_samples=num_samples,
                idx_iter=idx_iter,
            )
        for _ in range(max_iter_gaussian):
            gs_output_dict = self._model.train_gaussian_one_step(
                data_dict,
                dxyz_nograd=output_dict['dxyz'].detach(),
                drot_nograd=output_dict['drot'].detach(),
                num_samples=num_samples,
            )
        self._model.transform_gaussian_to(
                t=cur_t,
                dxyz=output_dict['dxyz'],
                drot=output_dict['drot'],
                dxyz_node=output_dict['dxyz_node'],
                drot_node=output_dict['drot_node'],
                eepose=data_dict['eepose'],
                openness=data_dict['openness'],
            )
        # self.logger.log_world_model_update(
        #     data_dict=data_dict,
        #     world_model=self,
        #     cur_t=cur_t,
        #     num_future_frames=self.num_future_frames,
        #     dt=cur_t - last_t,
        # )
        return
    
    def predict(
        self,
        num_future_frames: int,
        dt: float,
        ) -> Dict:
        if self.bool_wm_predict_velmappc:
            return self.predict_velmappc(dt)
        else:
            return self.predict_images(num_future_frames, dt)

    def predict_images(
        self,
        num_future_frames: int,
        dt: float,
        ) -> Dict:
        '''
        Args:
            num_future_frames: (int)
            dt: (float)
        Return:
            Dict[str, torch.Tensor]
                'image_list': [num_future_frames, num_cam, 3, H, W] (range [0-1])
                'depth_list': [num_future_frames, num_cam, 3, H, W]
                'mask_list': [num_future_frames, num_cam, 1, H, W]
        '''
        assert self._model is not None, "Error: World model is not initialized."
        num_cam = self.num_cam
        device = self.device
        cur_t = self._model.network_t.item()
        deform_tracker = {
            "network_t": self._model.network_t.clone(),
            "dxyz": self._model.dxyz.clone(),
            "drot": self._model.drot.clone(),
            "dxyz_node": self._model.dxyz_node.clone(),
            "drot_node": self._model.drot_node.clone(),
            "eepose": self._model.eepose.clone(),
            "openness": self._model.openness.clone(),
        }
        target_time_list, image_list, depth_list = [], [], []
        eepose_list, openness_list = [], []
        for i in range(num_future_frames):
            data_dict_ = {
                "frame_ids": torch.ones(num_cam, device=device) * (cur_t + dt * (i+1)),
                "views": self._views_dict["views"],
                "viewmats": self._views_dict["viewmats"],
                "Ks": self._views_dict["Ks"],
                "image_height": self._views_dict["image_height"],
                "image_width": self._views_dict["image_width"],
                "dt": torch.ones(num_cam, device=device) * (dt),
                "cam_names": self._cam_names,
            }
            output_dict = self._model.evaluate(
                data_dict_,
                deform_tracker=deform_tracker,
                bool_canonical=False,
                cam_names_eval=self._cam_names,
                metric_logger=self.logger,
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
            target_time_list.append(output_dict["network_t"])
            eepose_list.append(output_dict["eepose"])
            openness_list.append(output_dict["openness"])

        eval_dict = {
            "image_list": image_list,
            "depth_list": depth_list,
            "semantic_mask_list": None,
            "target_time_list": target_time_list,
            "eepose_list": eepose_list,
            "openness_list": openness_list,
        }
        # self.logger.log_world_model_predict(
        #     world_model=self,
        #     eval_dict=eval_dict,
        #     cur_t=cur_t,
        #     num_future_frames=num_future_frames,
        #     dt=dt,
        # )
        return eval_dict
    
    def predict_velmappc(self, dt:float) -> Dict:
        '''
        Args:
            num_future_frames: (int)
            dt: (float)
        Return:
            Dict[str, torch.Tensor]
                'image_list': [num_future_frames, num_cam, 3, H, W] (range [0-1])
                'depth_list': [num_future_frames, num_cam, 3, H, W]
                'mask_list': [num_future_frames, num_cam, 1, H, W]
        '''
        assert self._model is not None, "Error: World model is not initialized."
        num_cam = self.num_cam
        device = self.device
        cur_t = self._model.network_t.item()
        # eval current & future data
        deform_tracker = {
            "network_t": self._model.network_t.clone(),
            "dxyz": self._model.dxyz.clone(),
            "drot": self._model.drot.clone(),
            "dxyz_node": self._model.dxyz_node.clone(),
            "drot_node": self._model.drot_node.clone(),
            "eepose": self._model.eepose.clone(),
            "openness": self._model.openness.clone(),
        }
        velmappc_list = []
        data_dict_ = {
            "frame_ids": torch.ones(num_cam, device=device) * (cur_t),
            "views": self._views_dict["views"],
            "viewmats": self._views_dict["viewmats"],
            "Ks": self._views_dict["Ks"],
            "image_height": self._views_dict["image_height"],
            "image_width": self._views_dict["image_width"],
            "dt": torch.ones(num_cam, device=device) * (dt),
            "cam_names": self._cam_names,
        }
        output_dict = self._model.evaluate(
            data_dict_,
            deform_tracker=deform_tracker,
            bool_canonical=False,
            cam_names_eval=self._cam_names,
            metric_logger=self.logger,
        )
        velmappc_list.append(output_dict["velmap_pc"])

        eval_dict = {
            "velmappc_list": velmappc_list,
        }
        # self.logger.log_world_model_predict(
        #     world_model=self,
        #     eval_dict=eval_dict,
        #     cur_t=cur_t,
        #     num_future_frames=num_future_frames,
        #     dt=dt,
        # )
        return eval_dict