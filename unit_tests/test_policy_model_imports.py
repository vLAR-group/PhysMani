"""Regression tests for policy model import boundaries."""

import subprocess
import sys
import unittest


class PolicyModelImportTest(unittest.TestCase):

    def test_policy_models_do_not_import_legacy_packages(self):
        code = """
import sys
from physmani_policy.models.act3d import Act3D
from physmani_policy.models.diffuser_actor import DiffuserActor
from physmani_policy.models.foresight_diffuser_actor_v6 import ForesightDiffuserActorV6

legacy_packages = ("diffuser_actor", "submodules.fps")
loaded = sorted(
    name
    for name in sys.modules
    if any(
        name == package or name.startswith(package + ".")
        for package in legacy_packages
    )
)
if loaded:
    raise AssertionError("Legacy packages loaded: " + ", ".join(loaded))
"""
        result = subprocess.run(
            [sys.executable, "-c", code],
            check=False,
            capture_output=True,
            text=True,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=result.stdout + result.stderr,
        )


if __name__ == "__main__":
    unittest.main()
