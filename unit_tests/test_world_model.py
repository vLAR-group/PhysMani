"""Lock WorldModel prediction behavior before moving the class."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from physmani_wm.world_model import WorldModel


class WorldModelPredictionTest(unittest.TestCase):
    def setUp(self):
        # Skip camera-file loading and model initialization.
        self.world = WorldModel.__new__(WorldModel)
        self.world.device = torch.device("cpu")
        self.world.logger = object()
        self.world._model = None
        self.world._cam_names = ["front", "8", "16", "36"]
        self.world._views_dict = {
            "views": [{"cam_name": name} for name in self.world._cam_names],
            "viewmats": torch.eye(4).repeat(4, 1, 1),
            "Ks": torch.eye(3).repeat(4, 1, 1),
            "image_height": 256,
            "image_width": 256,
        }

    def test_predict_routes_to_the_selected_mode(self):
        for use_velmap in (False, True):
            with self.subTest(use_velmap=use_velmap):
                self.world.bool_wm_predict_velmappc = use_velmap
                with patch.object(self.world, "predict_images") as images:
                    with patch.object(self.world, "predict_velmappc") as velmap:
                        result = self.world.predict(3, 0.05)
                        if use_velmap:
                            velmap.assert_called_once_with(0.05)
                            images.assert_not_called()
                            self.assertIs(result, velmap.return_value)
                        else:
                            images.assert_called_once_with(3, 0.05)
                            velmap.assert_not_called()
                            self.assertIs(result, images.return_value)

    def test_prediction_requires_an_initialized_model(self):
        for method, args in (
            (self.world.predict_images, (3, 0.05)),
            (self.world.predict_velmappc, (0.05,)),
        ):
            with self.subTest(method=method.__name__):
                with self.assertRaisesRegex(AssertionError, "not initialized"):
                    method(*args)

    def test_velmap_prediction_preserves_arguments_output_and_model_state(self):
        state = {
            "network_t": torch.tensor(1.25),
            "dxyz": torch.zeros(2, 3),
            "drot": torch.tensor([[1.0, 0.0, 0.0, 0.0]]).repeat(2, 1),
            "dxyz_node": torch.zeros(1, 3),
            "drot_node": torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
            "eepose": torch.tensor([0.1, 0.2, 0.3, 0.0, 0.0, 0.0, 1.0]),
            "openness": torch.tensor([1.0]),
        }
        original = {name: value.clone() for name, value in state.items()}
        expected_velmap = torch.tensor([
            [0.1, 0.2, 0.3, 1.0, -2.0, 3.0, -4.0, 5.0, -6.0],
            [0.4, 0.5, 0.6, -7.0, 8.0, -9.0, 10.0, -11.0, 12.0],
        ], dtype=torch.float32)

        def evaluate(data, *, deform_tracker, bool_canonical,
                    cam_names_eval, metric_logger):
            self.assertEqual(set(data), {
                "frame_ids", "views", "viewmats", "Ks",
                "image_height", "image_width", "dt", "cam_names",
            })
            torch.testing.assert_close(
                data["frame_ids"], torch.full((4,), 1.25))
            torch.testing.assert_close(data["dt"], torch.full((4,), 0.05))
            for key in ("views", "viewmats", "Ks"):
                self.assertIs(data[key], self.world._views_dict[key])
            self.assertEqual(data["image_height"], 256)
            self.assertEqual(data["image_width"], 256)
            self.assertEqual(data["cam_names"], ["front", "8", "16", "36"])
            self.assertEqual(cam_names_eval, ["front", "8", "16", "36"])
            self.assertIs(metric_logger, self.world.logger)
            self.assertIs(bool_canonical, False)
            self.assertEqual(set(deform_tracker), set(original))

            # Mutating the prediction snapshot must not mutate model state.
            for name, value in deform_tracker.items():
                torch.testing.assert_close(value, original[name])
                self.assertNotEqual(value.data_ptr(), state[name].data_ptr())
                value.add_(100.0)
            return {"velmap_pc": expected_velmap}

        model = SimpleNamespace(**state, evaluate=Mock(side_effect=evaluate))
        self.world._model = model

        result = self.world.predict_velmappc(dt=0.05)

        model.evaluate.assert_called_once()
        self.assertEqual(set(result), {"velmappc_list"})
        self.assertIsInstance(result["velmappc_list"], list)
        self.assertEqual(len(result["velmappc_list"]), 1)
        self.assertIs(result["velmappc_list"][0], expected_velmap)
        for name, expected in original.items():
            torch.testing.assert_close(getattr(model, name), expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)