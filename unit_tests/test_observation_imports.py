"""Exercise observation updates without training or model imports."""

import subprocess
import sys
import unittest
from pathlib import Path


PROBE = r"""
import importlib.abc
import sys
from types import SimpleNamespace

blocked = {
    "diffuser_actor",
    "diffusers",
    "flash_attn",
    "dgl",
    "datasets_module",
    "utils",
}
attempted = []


class RejectImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            attempted.append(fullname)
            raise ImportError(
                "Forbidden observation dependency: " + fullname
            )


sys.meta_path.insert(0, RejectImports())

import numpy as np
from physmani_bench.env import update_obs
importlib.import_module("physmani_bench.episode_io")

rgb = np.full((2, 2, 3), 0.5, dtype=np.float32)
depth = np.full((2, 2), 0.5, dtype=np.float32)
mask = np.ones((2, 2, 3), dtype=np.float32)

camera = SimpleNamespace(
    get_name=lambda: "8",
    handle_explicitly=lambda: None,
    capture_rgb=lambda: rgb.copy(),
    capture_depth=lambda: depth.copy(),
    get_matrix=lambda: np.eye(4, dtype=np.float32),
    get_intrinsic_matrix=lambda: np.eye(3, dtype=np.float32),
    get_near_clipping_plane=lambda: 0.1,
    get_far_clipping_plane=lambda: 1.1,
)
mask_camera = SimpleNamespace(
    handle_explicitly=lambda: None,
    capture_rgb=lambda: mask.copy(),
)

obs = SimpleNamespace()
update_obs(obs, ["8"], [camera], [mask_camera])

expected = np.array([
    [[0., 0., 0.6], [0.6, 0., 0.6]],
    [[0., 0.6, 0.6], [0.6, 0.6, 0.6]],
], dtype=np.float32)

np.testing.assert_allclose(obs.cam8_point_cloud, expected)
assert obs.cam8_point_cloud.dtype == np.float32
np.testing.assert_array_equal(obs.cam8_rgb, rgb * 255)
np.testing.assert_array_equal(obs.cam8_depth, depth)
np.testing.assert_array_equal(obs.cam8_mask, mask)

assert not attempted, attempted
loaded = sorted(
    name for name in sys.modules
    if name.split(".")[0] in blocked
)
assert not loaded, loaded
"""


class ObservationImportTest(unittest.TestCase):
    def test_real_pointcloud_path_without_training_or_models(self):
        result = subprocess.run(
            [sys.executable, "-c", PROBE],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=result.stdout + result.stderr,
        )


if __name__ == "__main__":
    unittest.main()