"""Preserve evaluation helper behavior before migration."""

import json
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from physmani_bench.evaluation_utils import (
    get_gripper_loc_bounds,
    load_instructions,
    round_floats,
)


class EvaluationUtilityTest(unittest.TestCase):
    def test_instruction_loading_and_filters(self):
        base = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        instructions = {
            "task_a": {0: base, 1: base + 10},
            "task_b": {0: base + 20},
        }

        self.assertIsNone(load_instructions(None))

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "instructions.pkl"
            with path.open("wb") as stream:
                pickle.dump(instructions, stream)

            loaded = load_instructions(path)
            self.assertEqual(set(loaded), set(instructions))
            for task, variations in instructions.items():
                self.assertEqual(set(loaded[task]), set(variations))
                for variation, expected in variations.items():
                    actual = loaded[task][variation]
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertEqual(actual.dtype, expected.dtype)

            selected = load_instructions(
                path, tasks=["task_a"], variations=[1]
            )
            self.assertEqual(set(selected), {"task_a"})
            self.assertEqual(set(selected["task_a"]), {1})
            self.assertTrue(
                torch.equal(selected["task_a"][1], base + 10)
            )

            self.assertEqual(
                load_instructions(path, tasks=[]),
                {},
            )
            self.assertEqual(
                load_instructions(path, variations=[]),
                {"task_a": {}, "task_b": {}},
            )

    def test_workspace_selection_union_and_buffer(self):
        bounds = {
            "task_a": [[-1, -2, -3], [1, 2, 3]],
            "task_b": [[-4, 0, -1], [0, 5, 2]],
        }

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "bounds.json"
            path.write_text(json.dumps(bounds), encoding="utf-8")

            selected = get_gripper_loc_bounds(
                str(path), buffer=0.25, task="task_a"
            )
            np.testing.assert_array_equal(
                selected,
                [
                    [-1.25, -2.25, -3.25],
                    [1.25, 2.25, 3.25],
                ],
            )

            for task in (None, "unknown_task"):
                with self.subTest(task=task):
                    combined = get_gripper_loc_bounds(
                        str(path), buffer=0.25, task=task
                    )
                    np.testing.assert_array_equal(
                        combined,
                        [
                            [-4.25, -2.25, -3.25],
                            [1.25, 5.25, 3.25],
                        ],
                    )

    def test_rounding_preserves_nested_result_structure(self):
        original = {
            "mean": 0.123456,
            "variations": (1.234, {"score": -2.346}),
            "metadata": [3, True, None, "task_a"],
        }

        rounded = round_floats(original)

        self.assertEqual(
            rounded,
            {
                "mean": 0.12,
                "variations": [1.23, {"score": -2.35}],
                "metadata": [3, True, None, "task_a"],
            },
        )
        self.assertEqual(original["mean"], 0.123456)
        self.assertIsInstance(original["variations"], tuple)
        self.assertEqual(original["variations"][1]["score"], -2.346)


if __name__ == "__main__":
    unittest.main()