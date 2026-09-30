"""Opt-in GPU baseline for the real world-model server handlers."""

import hashlib
import json
import os
from pathlib import Path
import random
import tempfile
import unittest

import numpy as np
import torch


@unittest.skipUnless(
    os.environ.get("PHYSMANI_RUN_WM_GPU") == "1",
    "Requires explicit opt-in for the real WM GPU smoke.",
)
class WorldModelRealTest(unittest.TestCase):
    def test_init_update_predict(self):
        from test_wm_inputs import CAMERAS, FIXTURE, ROOT, load_wm_frame
        from physmani_bench.io_utils import read_pkl
        from physmani_wm.world_server import WorldModelServer

        self.assertTrue(torch.cuda.is_available())
        source_sha = os.environ["PHYSMANI_WM_SOURCE_SHA"]
        self.assertEqual(len(source_sha), 40)

        episode = FIXTURE / (
            "lane0/beat_the_rotating_buzz/episodes/"
            "beat_the_rotating_buzz/variation0/episode0/demo/episode0"
        )
        self.assertTrue(episode.is_dir())

        times = [
            float(
                read_pkl(episode / f"expert_info/{index}.pkl")
                ["debug_info"]["t"]
            )
            for index in (0, 1)
        ]
        dt = 0.05
        self.assertAlmostEqual(times[1] - times[0], dt, places=7)

        frames = [
            load_wm_frame(episode, index)[0]
            for index in (0, 1)
        ]

        output_root = ROOT / "eval_logs"
        output_root.mkdir(parents=True, exist_ok=True)
        output = Path(tempfile.mkdtemp(
            prefix="s3_wm_baseline_",
            dir=str(output_root),
        ))
        print(f"Artifacts: {output}", flush=True)

        config = {
            "episode_dir": str(episode.resolve()),
            "cam_names": list(CAMERAS),
            "num_init_gaussian": 25000,
            "max_iter_cano_gaussian": 3500,
            "max_iter_network": 50,
            "max_iter_gaussian": 7,
            "num_future_frames": 10,
            "bool_mask": False,
            "bool_wm_predict_velmappc": True,
        }
        metadata = {
            "source_sha": source_sha,
            "test_sha256": hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            "episode": str(episode.resolve()),
            "recorded_times": times,
            "dt": dt,
            "seed": 0,
            "config": config,
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
            "status": "started",
        }
        manifest = output / "manifest.json"
        manifest.write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        torch.save(frames, output / "inputs.pt")

        # Match the production server startup settings.
        previous_cublas = os.environ.pop(
            "CUBLAS_WORKSPACE_CONFIG", None
        )
        if previous_cublas is not None:
            self.addCleanup(
                os.environ.__setitem__,
                "CUBLAS_WORKSPACE_CONFIG",
                previous_cublas,
            )
        self.addCleanup(
            setattr,
            torch.backends.cudnn,
            "benchmark",
            torch.backends.cudnn.benchmark,
        )
        self.addCleanup(
            torch.use_deterministic_algorithms,
            torch.are_deterministic_algorithms_enabled(),
            warn_only=torch.is_deterministic_algorithms_warn_only_enabled(),
        )
        self.addCleanup(
            torch.set_float32_matmul_precision,
            torch.get_float32_matmul_precision(),
        )
        torch.backends.cudnn.benchmark = True
        torch.use_deterministic_algorithms(False)
        torch.set_float32_matmul_precision("medium")

        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)

        server = WorldModelServer()
        response = server.initialize(
            device="cuda:0",
            model_args=config,
        )
        self.assertEqual(response["status"], "success", response)

        def infer(request):
            print(f"Running {request['type']}", flush=True)
            result = server.infer(request)
            self.assertEqual(result["status"], "success", result)
            return result

        def snapshot():
            model = server._world_model._model
            names = (
                "network_t",
                "dxyz",
                "drot",
                "dxyz_node",
                "drot_node",
                "eepose",
                "openness",
            )
            state = {
                name: getattr(model, name).detach().cpu().clone()
                for name in names
            }
            for name, value in state.items():
                self.assertTrue(
                    torch.isfinite(value).all().item(),
                    name,
                )
            return state

        response = infer({
            "type": "init",
            "log_dir": str(output / "server_logs"),
            **frames[0],
        })
        self.assertAlmostEqual(
            float(response["network_t"]), 0.0, places=6
        )
        torch.save(snapshot(), output / "init_state.pt")

        response = infer({
            "type": "update",
            "rgb": frames[1]["rgb"],
            "pcd": frames[1]["pcd"],
            "depth": frames[1]["depth"],
            "gripper": frames[1]["gripper"][0].clone(),
            "mask": None,
            "last_t": 0.0,
            "cur_t": dt,
            "num_samples": 3,
        })
        self.assertAlmostEqual(
            float(response["network_t"]), dt, places=6
        )
        before_predict = snapshot()
        torch.save(before_predict, output / "update_state.pt")

        response = infer({
            "type": "predict",
            "num_future_frames": config["num_future_frames"],
            "dt": dt,
        })
        self.assertEqual(len(response["velmappc_list"]), 1)
        velocity_map = response["velmappc_list"][0].detach().cpu()
        self.assertEqual(velocity_map.ndim, 2)
        self.assertGreater(velocity_map.shape[0], 0)
        self.assertEqual(velocity_map.shape[1], 9)
        self.assertEqual(velocity_map.dtype, torch.float32)
        self.assertTrue(torch.isfinite(velocity_map).all().item())

        after_predict = snapshot()
        for name, expected in before_predict.items():
            self.assertTrue(
                torch.equal(after_predict[name], expected),
                f"Prediction changed tracker field: {name}",
            )

        torch.save(velocity_map, output / "velmap_pc.pt")
        metadata.update({
            "status": "passed",
            "velmap_shape": list(velocity_map.shape),
            "velmap_min": velocity_map.min().item(),
            "velmap_max": velocity_map.max().item(),
        })
        manifest.write_text(
            json.dumps(metadata, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"Real WM baseline: PASS; artifacts: {output}", flush=True)


if __name__ == "__main__":
    unittest.main(verbosity=2)