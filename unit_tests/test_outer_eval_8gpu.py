import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


OUTER_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = OUTER_ROOT / "scripts/exp/physmani_eval/start_eval_8gpu.py"
spec = importlib.util.spec_from_file_location("outer_eval_8gpu", SCRIPT)
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class OuterEvaluationLauncherTest(unittest.TestCase):
    def test_outer_scripts_use_outer_assets_and_preserve_lane_allocation(self):
        self.assertEqual(launcher.OUTER_ROOT, OUTER_ROOT)
        self.assertEqual(
            launcher.ROOT, OUTER_ROOT)
        self.assertEqual(launcher.RUNS, OUTER_ROOT / "eval_logs/_8gpu_runs")
        lanes = launcher.lanes_config()
        self.assertEqual(len(lanes), 8)
        tasks = [task for lane in lanes for task in lane["tasks"]]
        self.assertEqual(len(set(tasks)), 16)
        for gpu, lane in enumerate(lanes):
            first = gpu * 4 if gpu < 4 else 20 + (gpu - 4) * 4
            self.assertEqual(lane["cpus"],
                             list(range(first, first + 4)) +
                             list(range(first + 40, first + 44)))
            self.assertEqual(lane["node"], gpu // 4)
            self.assertEqual(lane["policy_port"], 18765 + gpu)
            self.assertEqual(lane["world_port"], 18865 + gpu)
        for name in (
            "eval_sim_3dafdprf_policy_server.sh",
            "eval_sim_3dafdprf_world_server.sh",
            "eval_sim_3dafdprfv6_nogateadapter_client.sh",
        ):
            self.assertTrue((SCRIPT.parent / name).is_file())

    def test_outer_repository_is_checked(self):
        with mock.patch.object(launcher.subprocess, "check_output",
                               return_value="outer\n") as git:
            self.assertEqual(launcher.check_source_heads("outer"),
                             {"outer_head": "outer"})
        self.assertEqual(
            [call.kwargs["cwd"] for call in git.call_args_list],
            [launcher.OUTER_ROOT])

    def test_wrong_sha_fails_before_hardware_checks(self):
        for outputs in (["wrong\n"],):
            with self.subTest(outputs=outputs):
                with mock.patch.object(launcher.subprocess, "check_output",
                                       side_effect=outputs):
                    with mock.patch.object(launcher.shutil, "which") as which:
                        with self.assertRaises(RuntimeError):
                            launcher.preflight("outer")
                        which.assert_not_called()

    def test_check_does_not_launch_or_create_a_run(self):
        result = ({}, [], {"outer_head": "outer"}, "/python")
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "runs"
            with mock.patch.object(launcher, "RUNS", runs):
                with mock.patch.object(launcher, "preflight",
                                       return_value=result) as preflight:
                    with mock.patch.object(launcher.subprocess, "Popen") as popen:
                        with mock.patch.object(launcher.os, "chdir"):
                            with mock.patch.object(sys, "argv", [
                                str(SCRIPT), "--check",
                                "--expect-outer-head", "outer",
                            ]):
                                launcher.main()
            preflight.assert_called_once_with("outer")
            popen.assert_not_called()
            self.assertFalse(runs.exists())

    def test_launch_records_outer_head_and_uses_outer_lane_script(self):
        result = (
            {},
            ["%s, GPU-%s, 0" % (gpu, gpu) for gpu in range(8)],
            {"outer_head": "outer"},
            "/python",
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "eval_logs").mkdir()
            runs = root / "runs"
            with mock.patch.object(launcher, "ROOT", root), \
                    mock.patch.object(launcher, "OUTER_ROOT", root), \
                    mock.patch.object(launcher, "RUNS", runs), \
                    mock.patch.object(launcher, "preflight", return_value=result), \
                    mock.patch.object(launcher.os, "chdir"), \
                    mock.patch.object(launcher.subprocess, "Popen") as popen, \
                    mock.patch.object(launcher, "identity", return_value={
                        "pid": 123, "ticks": "1", "pgid": 123, "state": "S"}), \
                    mock.patch.object(sys, "argv", [
                        str(SCRIPT),
                        "--expect-outer-head", "outer",
                    ]):
                launcher.main()
            config_path, = runs.glob("*/run.json")
            config = json.loads(config_path.read_text())
            self.assertNotIn("head", config)
            self.assertEqual(config["outer_head"], "outer")
            self.assertEqual(config["outer_root"], str(root))
            self.assertEqual(Path(config["output"]).parent, root / "eval_logs")
            self.assertEqual(config["target"], 640)
            self.assertEqual(config["checkpoint"], 99999)
            self.assertEqual(config["seed"], 0)
            self.assertEqual(len(popen.call_args_list), 8)
            for call in popen.call_args_list:
                self.assertEqual(call.args[0][4], str(SCRIPT))
                self.assertEqual(call.kwargs["cwd"], root)
                self.assertTrue(call.kwargs["start_new_session"])


if __name__ == "__main__":
    unittest.main()
