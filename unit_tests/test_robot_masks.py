"""Preserve robot segmentation groups used by the world model."""

import unittest

import torch

from physmani_bench.env import (
    ARM2Joint,
    Joint2ARM,
    get_mask_with_obj_indices_ts,
)


class RobotMaskTest(unittest.TestCase):
    def test_end_effector_and_fingertip_selection(self):
        colors = torch.tensor(
            [
                [39, 0, 0],
                [35, 0, 0],
                [31, 0, 0],
                [34, 0, 0],
                [46, 0, 0],
                [0, 0, 0],
                [39, 1, 0],
            ],
            dtype=torch.float32,
        )
        original_colors = colors.clone()

        cases = (
            (6, [True, True, False, False, False, False, False]),
            (7, [False, False, True, False, False, False, False]),
            (8, [False, False, False, True, False, False, False]),
        )

        for joint, expected_values in cases:
            with self.subTest(joint=joint):
                selected = get_mask_with_obj_indices_ts(
                    colors,
                    Joint2ARM[joint],
                )
                expected = torch.tensor(expected_values, dtype=torch.bool)

                self.assertEqual(selected.dtype, torch.bool)
                self.assertTrue(torch.equal(selected, expected))

                for color in colors[selected].tolist():
                    self.assertEqual(ARM2Joint[tuple(color)], joint)

        self.assertTrue(torch.equal(colors, original_colors))


if __name__ == "__main__":
    unittest.main(verbosity=2)
