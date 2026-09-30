"""Preserve the Gaussian checkpoint format before migration."""

import pickle
import tempfile
import unittest
from pathlib import Path

import torch

from physmani_wm.gs_utils import GaussianModel


class GaussianCheckpointTest(unittest.TestCase):
    FIELDS = (
        ("xyzs", "_xyz"),
        ("opacities", "_opacity"),
        ("scales", "_scaling"),
        ("rotations", "_rotation"),
        ("features_dc", "_features_dc"),
    )

    def make_weights(self):
        return {
            "xyzs": torch.arange(6, dtype=torch.float32).reshape(2, 3),
            "opacities": torch.tensor([[-2.0], [3.0]]),
            "scales": torch.tensor(
                [[-1.0, -2.0, -3.0], [1.0, 2.0, 3.0]]
            ),
            "rotations": torch.tensor(
                [[0.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]]
            ),
            "features_dc": torch.arange(
                6, dtype=torch.float32
            ).reshape(2, 1, 3),
        }

    def assert_tensor_preserved(self, actual, expected):
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertEqual(actual.device, expected.device)
        self.assertTrue(torch.equal(actual, expected))

    def test_saved_checkpoint_is_a_plain_tensor_dictionary(self):
        weights = self.make_weights()
        model = GaussianModel(sh_degree=0)
        for key, attribute in self.FIELDS:
            setattr(model, attribute, weights[key].clone())

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gaussian.pkl"
            model.save_ckpt(str(path))
            with path.open("rb") as stream:
                saved = pickle.load(stream)

        self.assertIs(type(saved), dict)
        self.assertEqual(set(saved), set(weights))
        for key, attribute in self.FIELDS:
            with self.subTest(field=key):
                self.assert_tensor_preserved(saved[key], weights[key])
                self.assert_tensor_preserved(
                    getattr(model, attribute), weights[key]
                )

    def test_load_accepts_an_existing_plain_tensor_dictionary(self):
        weights = self.make_weights()
        model = GaussianModel(sh_degree=0)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "existing.pkl"
            with path.open("wb") as stream:
                pickle.dump(weights, stream)
            model.load_ckpt(str(path))

        for key, attribute in self.FIELDS:
            with self.subTest(field=key):
                self.assert_tensor_preserved(
                    getattr(model, attribute), weights[key]
                )


if __name__ == "__main__":
    unittest.main(verbosity=2)
