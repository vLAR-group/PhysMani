"""Verify independent legacy pickle loading and current serialization."""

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

blocked = {
    "utils",
    "datasets_module",
    "diffuser_actor",
    "diffusers",
    "flash_attn",
    "dgl",
    "rlbench",
    "pyrep",
    "torch",
}
attempted = []


class RejectImports(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.split(".")[0] in blocked:
            attempted.append(fullname)
            raise ImportError("Forbidden dependency: " + fullname)


sys.meta_path.insert(0, RejectImports())

import numpy as np

from physmani_bench import io_utils
from physmani_bench.episode_types import LowDimObsDemo, LowDimObservation

demo = io_utils.read_pkl(Path(sys.argv[1]))

assert type(demo) is LowDimObsDemo
assert len(demo) == 2
assert all(type(demo[i]) is LowDimObservation for i in range(2))
np.testing.assert_array_equal(
    demo[1].gripper_pose,
    np.array([1, 0.25, 0.5, 0, 0, 0, 1], dtype=np.float32),
)

with tempfile.TemporaryDirectory() as directory:
    output = Path(directory) / "new_episode.pkl"
    io_utils.write_pkl(demo, output)

    payload = output.read_bytes()
    assert b"physmani_bench.episode_types" in payload
    assert b"utils.common_utils" not in payload

    with output.open("rb") as stream:
        restored = pickle.load(stream)

    assert type(restored) is LowDimObsDemo
    assert len(restored) == 2
    assert all(type(restored[i]) is LowDimObservation for i in range(2))
    for frame in range(2):
        np.testing.assert_array_equal(
            restored[frame].gripper_pose,
            demo[frame].gripper_pose,
        )

assert not attempted, attempted
loaded = sorted(
    name for name in sys.modules
    if name.split(".")[0] in blocked
)
assert not loaded, loaded
print("Legacy read and new pickle round trip: PASS")
"""


class LowDimCompatibilityTest(unittest.TestCase):

    def test_pickle_loading_without_legacy_or_model_dependencies(self):
        fixture = (
            Path(__file__).resolve().parent
            / "fixtures"
            / "low_dim_obs_legacy.pkl"
        )
        result = subprocess.run(
            [sys.executable, "-c", PROBE, str(fixture)],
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