"""Test world-server root selection without legacy utilities."""

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from physmani_wm import world_server


class WorldServerPathsTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

    def test_explicit_root_overrides_editable_layout(self):
        configured_root = self.root / "configured_data"
        module_path = (
            self.root
            / "repo"
            / "packages"
            / "physmani_wm"
            / "physmani_wm"
            / "world_server.py"
        )

        with patch.dict(
            os.environ,
            {"PHYSMANI_PROJECT_ROOT": str(configured_root)},
        ):
            with patch.object(world_server, "__file__", str(module_path)):
                actual = world_server._get_project_root()

        self.assertEqual(actual, configured_root)

    def test_editable_layout_preserves_repository_root(self):
        repository_root = self.root / "repo"
        module_path = (
            repository_root
            / "packages"
            / "physmani_wm"
            / "physmani_wm"
            / "world_server.py"
        )

        with patch.dict(os.environ, {"PHYSMANI_PROJECT_ROOT": ""}):
            with patch.object(world_server, "__file__", str(module_path)):
                actual = world_server._get_project_root()

        self.assertEqual(actual, repository_root)

    def test_installed_layout_defaults_to_working_directory(self):
        module_path = (
            self.root
            / "site-packages"
            / "physmani_wm"
            / "world_server.py"
        )

        with patch.dict(os.environ, {"PHYSMANI_PROJECT_ROOT": ""}):
            with patch.object(world_server, "__file__", str(module_path)):
                actual = world_server._get_project_root()

        self.assertEqual(actual, Path.cwd())


if __name__ == "__main__":
    unittest.main()
