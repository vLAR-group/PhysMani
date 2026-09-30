"""Preserve world-server initialization paths and logging behavior."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from physmani_bench.logger import BenchmarkLogger
from physmani_wm import world_server


class WorldServerInitTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()

        self.repo = self.root / "repo"
        self.cwd = self.root / "work"
        self.repo.mkdir()
        self.cwd.mkdir()

        previous_cwd = Path.cwd()
        self.addCleanup(os.chdir, previous_cwd)
        os.chdir(self.cwd)

        root_patch = patch.object(world_server, "PROJECT_ROOT", self.repo)
        root_patch.start()
        self.addCleanup(root_patch.stop)

        cuda_patch = patch.object(
            world_server.torch.cuda,
            "is_available",
            return_value=False,
        )
        cuda_patch.start()
        self.addCleanup(cuda_patch.stop)

    def test_init_preserves_path_selection_and_logger(self):
        relative_episode = Path("data/task/episode0")
        repo_episode = self.repo / relative_episode
        cwd_duplicate = self.cwd / relative_episode
        fallback_episode = self.cwd / "fallback/task/episode1"
        absolute_episode = self.root / "absolute/task/episode2"

        for directory in (
            repo_episode,
            cwd_duplicate,
            fallback_episode,
            absolute_episode,
        ):
            directory.mkdir(parents=True)

        cases = (
            (
                "repository_precedes_cwd",
                str(relative_episode),
                "run_logs/custom",
                repo_episode,
                self.repo / "run_logs/custom",
            ),
            (
                "repository_default_log",
                str(relative_episode),
                None,
                repo_episode,
                self.repo / "data/logs/episode0",
            ),
            (
                "cwd_fallback",
                "fallback/task/episode1",
                None,
                fallback_episode,
                self.cwd / "fallback/logs/episode1",
            ),
            (
                "absolute_paths",
                str(absolute_episode),
                str(self.root / "absolute_logs"),
                absolute_episode,
                self.root / "absolute_logs",
            ),
        )

        for name, episode, log_dir, expected_episode, expected_log in cases:
            with self.subTest(case=name):
                server = world_server.WorldModelServer()
                configured = server.initialize(
                    device="cpu",
                    episode_dir=episode,
                    cam_names=["front"],
                )
                self.assertEqual(configured["status"], "success")

                request = {
                    "type": "init",
                    "rgb": object(),
                    "pcd": object(),
                    "depth": object(),
                    "gripper": object(),
                }
                if log_dir is not None:
                    request["log_dir"] = log_dir

                model = Mock()
                model._model = None
                with patch.object(
                    world_server,
                    "WorldModel",
                    return_value=model,
                ) as constructor:
                    result = server.infer(request)

                self.assertEqual(result["status"], "success", result)
                self.assertIsNone(result["network_t"])
                constructor.assert_called_once()
                kwargs = constructor.call_args.kwargs
                self.assertEqual(kwargs["episode_dir"], expected_episode)
                self.assertEqual(kwargs["cam_names"], ["front"])
                self.assertEqual(str(kwargs["device"]), "cpu")

                logger = kwargs["logger"]
                self.assertIs(type(logger), BenchmarkLogger)
                self.assertEqual(logger.log_dir, expected_log)
                self.assertTrue(logger.bool_enable)
                self.assertTrue(expected_log.is_dir())
                self.assertEqual(logger._data, {})
                self.assertEqual(logger._t0_dict, {})

                logger.log("probe", 1.25)
                logger.save()
                with (expected_log / "metric_dict.json").open() as stream:
                    self.assertEqual(json.load(stream), {"probe": [1.25]})

                model.init.assert_called_once_with(
                    request["rgb"],
                    request["pcd"],
                    request["depth"],
                    request["gripper"],
                    None,
                )
                self.assertIs(server._world_model, model)


if __name__ == "__main__":
    unittest.main(verbosity=2)
