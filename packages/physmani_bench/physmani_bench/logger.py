"""Collection and metric logging for benchmark runs."""
import time
import torch
from pathlib import Path

from physmani_bench.collect import get_expert_info
from physmani_bench.demo_visualization import visualize_demo_data
from physmani_bench.episode_types import LowDimObsDemo
from physmani_bench.episode_writer import (
    save_observations,
    save_low_dim_obs,
    save_variation_number,
    save_variation_description,
    save_target_state,
    save_expert_info,
)
from physmani_bench.io_utils import write_json


class BenchmarkLogger:
    def __init__(self, log_dir: Path, bool_enable: bool = False):
        self._data = {}
        self.log_dir = Path(log_dir)
        Path(log_dir).mkdir(parents=True, exist_ok=True)
        self._t0_dict = {}
        self.bool_enable = bool_enable
        return

    def log_demo(self, obs, scene, task, action):
        from physmani_bench.env import update_obs
        if not self.bool_enable:
            return
        save_dir = Path(self.log_dir) / "demo"
        save_dir.mkdir(parents=True, exist_ok=True)
        variation = task.variation
        episode_index = task.real_episode_dir
        step_id = task.step_id - 1
        camera_names = task.cam_names
        camera_list = task.camera_list
        camera_mask_list = task.camera_mask_list
        descriptions = task.descriptions

        # get expert information
        expert_info_dict = get_expert_info(task)
        # update nerf cam
        update_obs(
            obs,
            camera_names=camera_names,
            cam_list=camera_list,
            cam_mask_list=camera_mask_list,
        )
        save_observations(
            obs,
            save_dir=save_dir/episode_index,
            frame_id=step_id,
            camera_names=camera_names,
            camera_list=camera_list,
            camera_mask_list=camera_mask_list,
        )
        if step_id == 0:
            self.low_dim_obs_demo = LowDimObsDemo()
        save_low_dim_obs(
            obs,
            save_dir=save_dir/episode_index,
            low_dim_obs_demo=self.low_dim_obs_demo,
        )
        save_variation_number(
            variation_number=variation,
            save_dir=save_dir/episode_index,
        )
        save_variation_description(
            description=descriptions,
            save_dir=save_dir/episode_index,
        )
        save_target_state(
            target_state_list=task.var2target_state_list,
            save_dir=save_dir/episode_index,
        )
        save_expert_info(
            expert_info_dict,
            save_dir=save_dir/episode_index,
            frame_id=step_id,
        )
        if step_id % 5 == 0:
            visualize_demo_data(
                episode_dir=save_dir/episode_index,
                frame_id=step_id,
                vis_dir=save_dir/episode_index/"vis",
                camera_names=camera_names,
            )
        return

    def log(self, name: str, val: float):
        if name not in self._data:
            self._data[name] = []
        self._data[name].append(val)
        return

    def save(self, path: str=None):
        if path is None:
            path = Path(self.log_dir) / "metric_dict.json"
        write_json(self._data, path)
        return

    def tik(self, name: str):
        if not self.bool_enable:
            return
        assert name not in self._t0_dict
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self._t0_dict[name] = time.time()
        return

    def tok(self, name: str):
        if not self.bool_enable:
            return
        assert name in self._t0_dict
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t1 = time.time()
        t0 = self._t0_dict[name]
        t = t1 - t0
        if f"time_{name}" not in self._data:
            self._data[f"time_{name}"] = []
        self._data[f"time_{name}"].append(t)
        del self._t0_dict[name]
        return
