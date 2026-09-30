"""Lock world server behavior before migration."""

import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch

from physmani_wm import world_server


class WorldModelServerTest(unittest.TestCase):
    def setUp(self):
        self.server = world_server.WorldModelServer()
        cuda_patch = patch.object(
            world_server.torch.cuda,
            "is_available",
            return_value=False,
        )
        cuda_patch.start()
        self.addCleanup(cuda_patch.stop)


    def test_project_root_preserves_relative_path_base(self):
        expected = Path(__file__).resolve().parents[1]
        with patch.dict(
            os.environ,
            {"PHYSMANI_PROJECT_ROOT": str(expected)},
        ):
            actual = world_server._get_project_root()

        self.assertEqual(actual, expected)

    def test_initialize_defers_model_creation_and_kwargs_take_priority(self):
        with patch.object(world_server, "WorldModel") as constructor:
            result = self.server.initialize(
                device="cpu",
                model_args={
                    "episode_dir": "data/example/episode0",
                    "cam_names": ["front"],
                    "num_future_frames": 3,
                    "bool_wm_predict_velmappc": False,
                },
                num_future_frames=7,
                bool_wm_predict_velmappc=True,
            )

        constructor.assert_not_called()
        self.assertEqual(result["status"], "success")
        self.assertEqual(result["device"], "cpu")
        self.assertTrue(self.server._initialized)
        self.assertIsNone(self.server._world_model)
        self.assertIsNone(self.server._init_error)
        self.assertEqual(
            self.server._episode_dir_str,
            "data/example/episode0",
        )
        self.assertEqual(self.server._cam_names, ["front"])
        self.assertEqual(self.server._num_future_frames, 7)
        self.assertTrue(self.server._bool_wm_predict_velmappc)
        self.assertEqual(self.server._num_init_gaussian, 25_000)
        self.assertEqual(self.server._max_iter_cano_gaussian, 3500)
        self.assertEqual(self.server._max_iter_gaussian, 10)
        self.assertEqual(self.server._max_iter_network, 10)
        self.assertFalse(self.server._bool_mask)

    def test_infer_requires_configuration_and_routes_requests(self):
        with self.assertRaises(RuntimeError):
            self.server.infer({"type": "predict"})

        self.server.initialize(device="cpu")

        for request_type in ("init", "update", "predict"):
            with self.subTest(request_type=request_type):
                request = {"type": request_type, "marker": object()}
                expected = {"marker": object()}
                with patch.object(
                    self.server,
                    "_handle_" + request_type,
                    return_value=expected,
                ) as handler:
                    result = self.server.infer(request)

                self.assertIs(result, expected)
                handler.assert_called_once_with(request)

        with self.assertRaises(ValueError):
            self.server.infer({"type": "unknown"})

    def test_predict_preserves_both_response_formats(self):
        image_output = {
            "image_list": [torch.ones(1, 3, 2, 2)],
            "depth_list": [torch.ones(1, 1, 2, 2)],
            "semantic_mask_list": None,
            "target_time_list": [torch.tensor(0.05)],
            "eepose_list": [torch.arange(7, dtype=torch.float32)],
            "openness_list": [torch.tensor([1.0])],
        }
        velmap_output = {
            "velmappc_list": [
                torch.arange(18, dtype=torch.float32).reshape(2, 9)
            ],
        }

        for velmap_mode, output in (
            (False, image_output),
            (True, velmap_output),
        ):
            with self.subTest(velmap_mode=velmap_mode):
                self.server.initialize(
                    device="cpu",
                    bool_wm_predict_velmappc=velmap_mode,
                )
                model = Mock()
                model.predict.return_value = output
                self.server._world_model = model

                result = self.server.infer({
                    "type": "predict",
                    "num_future_frames": 3,
                    "dt": 0.05,
                })

                model.predict.assert_called_once_with(
                    num_future_frames=3,
                    dt=0.05,
                )
                self.assertEqual(result["status"], "success")
                self.assertEqual(set(result), {"status"} | set(output))

                for key, expected in output.items():
                    if expected is None:
                        self.assertIsNone(result[key])
                        continue
                    self.assertEqual(len(result[key]), len(expected))
                    for actual, reference in zip(result[key], expected):
                        self.assertEqual(actual.device.type, "cpu")
                        self.assertTrue(torch.equal(actual, reference))


if __name__ == "__main__":
    unittest.main(verbosity=2)