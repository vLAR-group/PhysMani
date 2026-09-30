"""Verify evaluation helpers without legacy or model imports."""

import subprocess
import sys
import unittest
from pathlib import Path


PROBE = r"""
import importlib.abc
import sys
import unittest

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
            raise ImportError(
                "Forbidden evaluation dependency: " + fullname
            )


sys.meta_path.insert(0, RejectImports())

suite = unittest.defaultTestLoader.discover(
    start_dir="unit_tests",
    pattern="test_evaluation_utils.py",
)
assert suite.countTestCases() > 0, "No behavior tests discovered"

result = unittest.TextTestRunner(verbosity=2).run(suite)

assert not attempted, attempted
loaded = sorted(
    name for name in sys.modules
    if name.split(".")[0] in blocked
)
assert not loaded, loaded

if not result.wasSuccessful():
    raise SystemExit(1)

print("Evaluation helpers isolated behavior: PASS")
"""


class EvaluationUtilityImportTest(unittest.TestCase):

    def test_behavior_without_legacy_training_or_models(self):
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