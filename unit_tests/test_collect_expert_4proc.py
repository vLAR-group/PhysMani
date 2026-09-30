"""Test collection orchestration and data acceptance without a simulator."""

import importlib.util
import json
from pathlib import Path
import pickle
import tempfile
import unittest
from unittest.mock import Mock, patch


ROOT = Path(__file__).resolve().parents[1]
OUTER_ROOT = ROOT
SCRIPT = OUTER_ROOT / "scripts/exp/physmani_data/collect_expert_4proc.py"
SPEC = importlib.util.spec_from_file_location("collect_expert_4proc", SCRIPT)
launcher = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(launcher)


class CollectionLayoutTest(unittest.TestCase):
    def test_four_lanes_cover_sixteen_tasks_and_thirty_two_episodes(self):
        lanes = launcher.lanes()
        self.assertEqual(len(lanes), 4)
        tasks = [task for lane in lanes for task in lane["tasks"]]
        self.assertEqual(len(tasks), 16)
        self.assertEqual(len(set(tasks)), 16)
        self.assertEqual(len(tasks) * launcher.EPISODES, 32)
        for lane in lanes:
            self.assertEqual(len(lane["tasks"]), 4)
            for offset in (0, 2):
                self.assertEqual(lane["tasks"][offset] + "_high_speed",
                                 lane["tasks"][offset + 1])

    def test_physical_cores_and_ht_do_not_overlap(self):
        seen = set()
        for lane in launcher.lanes():
            cores = {cpu % 40 for cpu in lane["cpus"]}
            self.assertEqual(len(cores), 8)
            self.assertFalse(cores & seen)
            seen.update(cores)
            self.assertEqual(set(lane["cpus"]), cores | {cpu + 40 for cpu in cores})
            self.assertEqual({cpu // 20 for cpu in cores}, {lane["node"]})

    def test_shared_gpu_has_distinct_cache_directories(self):
        left, right = launcher.lanes()[2:]
        self.assertEqual(left["gpu"], right["gpu"])
        first = launcher.child_environment(left, Path("/new/run"), "GPU-test")
        second = launcher.child_environment(right, Path("/new/run"), "GPU-test")
        for key in ("TRITON_CACHE_DIR", "TORCHINDUCTOR_CACHE_DIR"):
            self.assertNotEqual(first[key], second[key])
        self.assertEqual(first["CUDA_VISIBLE_DEVICES"], "GPU-test")

    def test_real_public_rollout_receives_exactly_two_episodes(self):
        import physmani_bench.rlbench_env as module

        env = module.RLBenchEnv.__new__(module.RLBenchEnv)
        env.env = Mock()
        env.env.get_task.return_value.variation_count.return_value = 1
        env.image_size = (256, 256)
        env._environment_logger = None
        env._evaluate_task_on_one_variation = Mock(return_value=(0, True, 2))
        with patch.object(module, "init_multiple_cameras", return_value=([], [])), \
                patch.object(module, "task_file_to_task_class", return_value=object):
            env.evaluate_task_on_multiple_variations(
                actioner=object(), **launcher.rollout_kwargs("example", Path("/unused")))
        self.assertEqual(env._evaluate_task_on_one_variation.call_count, 1)
        self.assertEqual(env._evaluate_task_on_one_variation.call_args.kwargs["num_demos"], 2)
        self.assertEqual(env._evaluate_task_on_one_variation.call_args.kwargs["variation"], 0)

    def test_task_failures_stop_even_when_other_lane_succeeds(self):
        counter = launcher.FailureCounter()
        self.assertFalse(counter.record(0, True))
        self.assertFalse(counter.record(1, False))
        self.assertTrue(counter.record(0, True))

    def test_global_consecutive_failures_stop(self):
        counter = launcher.FailureCounter()
        self.assertFalse(counter.record(0, True))
        self.assertTrue(counter.record(1, True))

    def test_zero_reward_is_not_a_swallowed_execution_error(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name) / "task.log"
            path.write_text("Reward 0.00\nThe episode has terminated!\n")
            self.assertIsNone(launcher.swallowed_execution_error(path))
            path.write_text("Encounter error in actioner.predict at step 2\n")
            self.assertIn("actioner.predict", launcher.swallowed_execution_error(path))


class CollectionDataTest(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from physmani_bench.episode_types import LowDimObsDemo, LowDimObservation

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.task = "synthetic_task"
        self.data_paths = []
        for index in range(2):
            episode = self.root / "episodes" / self.task / "variation0" / ("episode%d" % index)
            data = episode / "demo" / episode.name
            data.mkdir(parents=True)
            self.data_paths.append(data)
            (episode / "metric_dict.json").write_text(json.dumps({
                "%s_variation0_epi%d_reward" % (self.task, index): [index]}))
            obs = LowDimObservation(np.zeros(7), 0, np.zeros(7), {
                "front_camera_intrinsics": np.eye(3),
                "front_camera_extrinsics": np.eye(4),
                "front_camera_near": 0.1, "front_camera_far": 10.0})
            demo = LowDimObsDemo()
            demo._observations = [obs, obs]
            self.dump(data / "low_dim_obs.pkl", demo)
            for name in ("variation_number.pkl", "variation_descriptions.pkl", "target_state.pkl"):
                self.dump(data / name, 0)
            self.dump(data / "expert_info/0.pkl", {"trajectory": np.zeros((1, 1, 8)), "stage": "test"})
            for folder in ("front_rgb", "front_depth", "front_mask", "vis"):
                self.touch(data / folder / "0.png")
            for camera in ("8", "16", "36"):
                for folder, suffix in (("images", "png"), ("depths", "png"),
                                       ("masks", "png"), ("poses", "pkl")):
                    self.touch(data / "nerf_data/0" / folder / (camera + "." + suffix))

    def touch(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"synthetic nonempty file")

    def dump(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(pickle.dumps(value))

    def test_accepts_zero_reward_and_known_extra_observation(self):
        result = launcher.validate_task(self.root, self.task)
        self.assertEqual([row["reward"] for row in result], [0, 1])
        self.assertEqual(result[0]["image_frames"], 1)
        self.assertEqual(result[0]["low_dim_frames"], 2)

    def test_rejects_missing_second_episode(self):
        import shutil
        shutil.rmtree(self.data_paths[1].parents[1])
        with self.assertRaisesRegex(RuntimeError, "Expected"):
            launcher.validate_task(self.root, self.task)

    def test_rejects_missing_camera_calibration_file(self):
        (self.data_paths[0] / "nerf_data/0/poses/36.pkl").unlink()
        with self.assertRaisesRegex(RuntimeError, "Missing frame output"):
            launcher.validate_task(self.root, self.task)

    def test_rejects_nonfinite_expert_actions(self):
        import numpy as np
        self.dump(self.data_paths[0] / "expert_info/0.pkl",
                  {"trajectory": np.full((1, 1, 8), np.nan), "stage": "test"})
        with self.assertRaisesRegex(RuntimeError, "Invalid expert trajectory"):
            launcher.validate_task(self.root, self.task)


class SupervisorTest(unittest.TestCase):
    def test_two_failures_stop_before_scheduling_another_task(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            calls = []

            def popen(command, **kwargs):
                calls.append(command)
                return Mock(pid=1000 + len(calls), poll=Mock(return_value=1))

            with patch.object(launcher.subprocess, "Popen", side_effect=popen), \
                    patch.object(launcher.signal, "signal"), \
                    patch.object(launcher.time, "sleep"):
                code = launcher.supervise(
                    root, root, {0: "GPU-0", 1: "GPU-1", 2: "GPU-2"}, 0,
                    source_heads={"outer_head": "2" * 40},
                )
            self.assertEqual(code, 1)
            self.assertEqual(len(calls), 4)
            state = json.loads((root / "run.json").read_text())
            self.assertEqual(state["status"], "STOPPED")
            self.assertEqual(state["outer_head"], "2" * 40)
            self.assertNotIn("head", state)
            self.assertTrue((root / "STOP").exists())

    def test_existing_stop_file_launches_no_children(self):
        with tempfile.TemporaryDirectory() as name:
            root = Path(name)
            (root / "STOP").touch()
            with patch.object(launcher.subprocess, "Popen") as popen, \
                    patch.object(launcher.signal, "signal"):
                code = launcher.supervise(
                    root, root, {0: "GPU-0", 1: "GPU-1", 2: "GPU-2"}, 0,
                    source_heads={"outer_head": "2" * 40},
                )
            popen.assert_not_called()
            self.assertEqual(code, 1)


if __name__ == "__main__":
    unittest.main()
