"""Verify benchmark logging without legacy or model imports."""

import subprocess
import sys
import unittest
from pathlib import Path


PROBE = r"""
import importlib.abc
import json
import pickle
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

blocked = {
    "utils",
    "datasets_module",
    "diffuser_actor",
    "diffusers",
    "flash_attn",
    "dgl",
}
attempted = []


class RejectImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            attempted.append(fullname)
            raise ImportError("Forbidden logger dependency: " + fullname)


sys.meta_path.insert(0, RejectImports())

import matplotlib
matplotlib.use("Agg")
import numpy as np
from physmani_bench.logger import BenchmarkLogger

task = SimpleNamespace(
    variation=2,
    real_episode_dir=Path("episode3"),
    step_id=1,
    cam_names=("front",),
    camera_list=[],
    camera_mask_list=[],
    descriptions=["Reach the target."],
    var2target_state_list=[[0.1, 0.2, 0.3]],
)
obs = SimpleNamespace(
    front_rgb=np.full((2, 2, 3), 80, dtype=np.uint8),
    front_depth=np.full((2, 2), 0.25, dtype=np.float32),
    front_mask=np.zeros((2, 2, 3), dtype=np.float32),
    gripper_pose=np.array(
        [0.1, 0.25, 0.5, 0, 0, 0, 1], dtype=np.float32
    ),
    gripper_open=1.0,
    joint_positions=np.arange(7, dtype=np.float32),
    gripper_joint_positions=np.array(
        [0.01, 0.02], dtype=np.float32
    ),
    misc={"frame_id": 0},
)
expert_info = {"stage": "test"}

with tempfile.TemporaryDirectory() as directory:
    root = Path(directory)
    disabled = BenchmarkLogger(root / "disabled", bool_enable=False)
    disabled.log_demo(None, None, None, None)
    assert list(disabled.log_dir.iterdir()) == []

    logger = BenchmarkLogger(root / "enabled", bool_enable=True)
    episode = logger.log_dir / "demo" / "episode3"

    with patch(
        "physmani_bench.logger.get_expert_info",
        return_value=expert_info,
    ) as expert, patch(
        "physmani_bench.env.update_obs"
    ) as update, patch(
        "physmani_bench.logger.visualize_demo_data"
    ) as visualize:
        logger.log_demo(obs, None, task, None)

        expert.assert_called_once_with(task)
        update.assert_called_once_with(
            obs,
            camera_names=task.cam_names,
            cam_list=task.camera_list,
            cam_mask_list=task.camera_mask_list,
        )
        visualize.assert_called_once_with(
            episode_dir=episode,
            frame_id=0,
            vis_dir=episode / "vis",
            camera_names=task.cam_names,
        )

    with patch(
        "physmani_bench.logger.torch.cuda.is_available",
        return_value=False,
    ), patch(
        "physmani_bench.logger.time.time",
        side_effect=[10.0, 10.25],
    ):
        logger.tik("render")
        logger.tok("render")

    assert logger._t0_dict == {}
    logger.log("reward", 1.25)
    logger.save()
    metrics = json.loads(
        (logger.log_dir / "metric_dict.json").read_text(encoding="utf-8")
    )
    assert metrics == {
        "time_render": [0.25],
        "reward": [1.25],
    }, metrics

    def read_artifact(relative_path):
        with (episode / relative_path).open("rb") as stream:
            return pickle.load(stream)

    demo = read_artifact("low_dim_obs.pkl")
    assert len(demo) == 1
    assert type(demo).__module__ == "physmani_bench.episode_types"
    assert type(demo[0]).__module__ == "physmani_bench.episode_types"
    np.testing.assert_array_equal(demo[0].gripper_pose, obs.gripper_pose)
    assert demo[0].misc["frame_id"] == 0

    assert read_artifact("expert_info/0.pkl") == expert_info
    assert read_artifact("variation_number.pkl") == task.variation
    assert read_artifact("variation_descriptions.pkl") == task.descriptions
    assert read_artifact("target_state.pkl") == task.var2target_state_list

    for folder in ("front_rgb", "front_depth", "front_mask"):
        assert (episode / folder / "0.png").is_file()

assert not attempted, attempted
loaded = sorted(
    name for name in sys.modules
    if name.split(".")[0] in blocked
)
assert not loaded, loaded
print("BenchmarkLogger isolated writing: PASS")
"""


class LoggerImportTest(unittest.TestCase):
    def test_logging_without_legacy_training_or_models(self):
        result = subprocess.run(
            [sys.executable, "-c", PROBE],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=120,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=result.stdout + result.stderr,
        )


if __name__ == "__main__":
    unittest.main()