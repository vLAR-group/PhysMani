"""Verify debug images without training or model imports."""

import subprocess
import sys
import unittest
from pathlib import Path


PROBE = r"""
import importlib.abc
import pickle
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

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
            raise ImportError("Forbidden visualization dependency: " + fullname)


sys.meta_path.insert(0, RejectImports())

import matplotlib
matplotlib.use("Agg")
import numpy as np
import torch
from PIL import Image
from rlbench.backend.const import DEPTH_SCALE
from rlbench.backend.utils import float_array_to_rgb_image
from physmani_bench.demo_visualization import visualize_demo_data
from physmani_bench.episode_types import LowDimObsDemo

cameras = ("front", "8", "16", "36")
size = 256
intrinsics = np.array([[256., 0., 128.], [0., 256., 128.], [0., 0., 1.]])
calibration = {
    "extrinsics": np.eye(4),
    "intrinsics": intrinsics,
    "near": 0.1,
    "far": 1.1,
}
depth = np.broadcast_to(
    np.linspace(0.2, 0.8, size, dtype=np.float32),
    (size, size),
).copy()
depth_image = float_array_to_rgb_image(depth, scale_factor=DEPTH_SCALE)
expected_masks = []
colors = []

with tempfile.TemporaryDirectory() as directory:
    episode = Path(directory) / "episode"
    episode.mkdir()
    vis_dir = Path(directory) / "vis"
    demo = LowDimObsDemo()
    demo._observations.append(SimpleNamespace(misc={
        "front_camera_" + key: value
        for key, value in calibration.items()
    }))
    with (episode / "low_dim_obs.pkl").open("wb") as stream:
        pickle.dump(demo, stream)

    for index, camera in enumerate(cameras):
        color = np.array([30 + index * 30, 80, 140], dtype=np.uint8)
        colors.append(color)
        rgb = np.broadcast_to(color, (size, size, 3)).copy()
        mask = np.full((size, size, 3), 40 + index * 40, dtype=np.uint8)
        expected_masks.append(mask)
        for folder, suffix, image in (
            ("images", "rgb", Image.fromarray(rgb)),
            ("depths", "depth", depth_image),
            ("masks", "mask", Image.fromarray(mask)),
        ):
            if camera == "front":
                path = episode / f"front_{suffix}/0.png"
            else:
                path = episode / f"nerf_data/0/{folder}/{camera}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            image.save(path)
        if camera != "front":
            path = episode / f"nerf_data/0/poses/{camera}.pkl"
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("wb") as stream:
                pickle.dump({
                    "extrinsic": calibration["extrinsics"],
                    "intrinsic": calibration["intrinsics"],
                    "near": calibration["near"],
                    "far": calibration["far"],
                }, stream)

    expert = {
        "trajectory": torch.tensor([0., 0., 0.6, 0., 0., 0., 1., 1.]),
        "stage": "reach",
        "debug_info": {
            "tip_cur_position": np.array([0., 0., 0.5]),
            "tar_position": np.array([0.05, 0., 0.6]),
            "t": 0.05,
        },
    }
    (episode / "expert_info").mkdir()
    with (episode / "expert_info/0.pkl").open("wb") as stream:
        pickle.dump(expert, stream)

    visualize_demo_data(episode, 0, vis_dir, cameras)
    output = vis_dir / "0.png"
    assert output.is_file()
    with Image.open(output) as image:
        assert image.format == "PNG"
        assert image.mode == "RGB"
        assert image.size == (1024, 1152), image.size
        pixels = np.array(image)
    for index, color in enumerate(colors):
        np.testing.assert_allclose(
            pixels[0, index * size], color, atol=1, rtol=0)
    np.testing.assert_array_equal(
        pixels[512:768], np.concatenate(expected_masks, axis=1))
    assert np.ptp(pixels[256:512]) > 0
    assert np.ptp(pixels[768:]) > 0

assert not attempted, attempted
loaded = sorted(name for name in sys.modules if name.split(".")[0] in blocked)
assert not loaded, loaded
print("Debug PNG: PASS; 1024x1152, four cameras, no training/model imports")
"""


class VisualizationImportTest(unittest.TestCase):

    def test_debug_image_without_legacy_training_or_models(self):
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