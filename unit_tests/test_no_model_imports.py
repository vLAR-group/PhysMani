"""Tests for the physmani_bench model-import boundary."""

import ast
from pathlib import Path
import subprocess
import sys
import unittest


FORBIDDEN_PACKAGES = (
    "diffusers",
    "flash_attn",
    "dgl",
    "diffuser_actor",
)

EXPECTED_MODEL_IMPORTS = {
    ("physmani_policy.models.act3d", "Act3D"),
    (
        "physmani_policy.models.diffuser_actor",
        "DiffuserActor",
    ),
    (
        "physmani_policy.models.foresight_diffuser_actor_v6",
        "ForesightDiffuserActorV6",
    ),
}

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
EVALUATE_POLICY_PATH = (
    REPOSITORY_ROOT
    / "packages"
    / "physmani_policy"
    / "physmani_policy"
    / "evaluate.py"
)
POLICY_BUILD_PATH = (
    REPOSITORY_ROOT
    / "packages"
    / "physmani_policy"
    / "physmani_policy"
    / "build.py"
)


def collect_model_imports(nodes):
    imports = set()

    for node in nodes:
        if not isinstance(node, ast.ImportFrom):
            continue
        if node.module is None:
            continue
        if not (
            node.module.startswith("diffuser_actor")
            or node.module.startswith("physmani_policy.models")
        ):
            continue

        for alias in node.names:
            imports.add((node.module, alias.name))

    return imports


class NoModelImportTest(unittest.TestCase):
    def test_root_package_does_not_load_model_modules(self):
        code = """
import sys
import physmani_bench

forbidden = ("diffusers", "flash_attn", "dgl", "diffuser_actor")
loaded = sorted(
    name
    for name in sys.modules
    if any(
        name == package or name.startswith(package + ".")
        for package in forbidden
    )
)

if loaded:
    raise RuntimeError(
        "Forbidden model modules loaded: " + ", ".join(loaded)
    )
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

    def test_evaluation_model_imports_are_deferred(self):
        evaluation_tree = ast.parse(
            EVALUATE_POLICY_PATH.read_text(encoding="utf-8")
        )
        build_tree = ast.parse(
            POLICY_BUILD_PATH.read_text(encoding="utf-8")
        )

        self.assertEqual(
            collect_model_imports(evaluation_tree.body),
            set(),
        )
        self.assertEqual(
            collect_model_imports(build_tree.body),
            set(),
        )

        load_models = next(
            node
            for node in build_tree.body
            if isinstance(node, ast.FunctionDef)
            and node.name == "load_models"
        )
        self.assertEqual(
            collect_model_imports(ast.walk(load_models)),
            EXPECTED_MODEL_IMPORTS,
        )

    def test_remote_evaluation_import_does_not_load_model_modules(self):
        code = """
import sys
import physmani_policy.evaluate as evaluation
from physmani_policy.build import load_models

if evaluation.load_models is not load_models:
    raise RuntimeError("Evaluation must use the package model builder")

forbidden = ("diffusers", "flash_attn", "dgl", "diffuser_actor")
loaded = sorted(
    name
    for name in sys.modules
    if any(
        name == package or name.startswith(package + ".")
        for package in forbidden
    )
)

if loaded:
    raise RuntimeError(
        "Forbidden model modules loaded: " + ", ".join(loaded)
    )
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
