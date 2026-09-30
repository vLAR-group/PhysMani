"""Verify isolated RLBenchEnv package imports."""

import subprocess
import sys
import unittest
from pathlib import Path


PROBE = r"""
import importlib
import importlib.abc
import sys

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
            raise ImportError("Forbidden environment dependency: " + fullname)


sys.meta_path.insert(0, RejectImports())

benchmark = importlib.import_module("physmani_bench.rlbench_env")
from physmani_bench.logger import BenchmarkLogger

assert benchmark.RLBenchEnv.__module__ == "physmani_bench.rlbench_env"
assert benchmark.BenchmarkLogger is BenchmarkLogger

assert not attempted, attempted
loaded = sorted(
    name for name in sys.modules
    if name.split(".")[0] in blocked
)
assert not loaded, loaded
"""


class RLBenchEnvImportTest(unittest.TestCase):
    def test_package_import_without_legacy_training_or_models(self):
        result = subprocess.run(
            [sys.executable, "-c", PROBE],
            cwd=Path(__file__).resolve().parents[1],
            capture_output=True,
            text=True,
            timeout=60,
            check=False,
        )
        self.assertEqual(
            result.returncode, 0, msg=result.stdout + result.stderr)


if __name__ == "__main__":
    unittest.main()