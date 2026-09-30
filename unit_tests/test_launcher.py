"""Verify launcher wiring without starting evaluation."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
OUTER_ROOT = ROOT
GPU_SCRIPT = Path("scripts/exp/physmani_eval/gpu0.sh")
CLIENT_SCRIPT = Path(
    "scripts/exp/physmani_eval/"
    "eval_sim_3dafdprfv6_nogateadapter_client.sh"
)


class LauncherTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(
            prefix="physmani-launcher-test-"
        )
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.trace = self.directory / "commands.jsonl"

        stub = (
            "#!" + sys.executable + "\n"
            "import json, os, sys\n"
            "record = {\n"
            "    'args': sys.argv[1:],\n"
            "    'cwd': os.getcwd(),\n"
            "    'gpu': os.environ.get('CUDA_VISIBLE_DEVICES'),\n"
            "}\n"
            "with open(os.environ['PHYS_BENCH_TRACE'], 'a') as stream:\n"
            "    stream.write(json.dumps(record) + '\\n')\n"
        )
        for name in ("bash", "xvfb-run"):
            path = self.directory / name
            path.write_text(stub, encoding="utf-8")
            path.chmod(0o755)

        self.environment = os.environ.copy()
        for name in list(self.environment):
            if name in ("BASH_ENV", "ENV") or name.startswith("BASH_FUNC_"):
                self.environment.pop(name)
        self.environment["PATH"] = (
            str(self.directory) + os.pathsep + os.defpath
        )
        self.environment["PHYS_BENCH_TRACE"] = str(self.trace)

    def run_script(self, script, arguments, cwd):
        self.trace.write_text("", encoding="utf-8")
        result = subprocess.run(
            ["/bin/bash", str(script), *arguments],
            input="\n",
            cwd=str(cwd),
            env=self.environment,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(
            result.returncode, 0, msg=result.stdout + result.stderr
        )
        return [
            json.loads(line)
            for line in self.trace.read_text().splitlines()
        ]

    def test_gpu_launcher_emits_valid_unique_client_commands(self):
        for cwd in (ROOT, self.directory):
            with self.subTest(cwd=cwd):
                records = self.run_script(
                    OUTER_ROOT / GPU_SCRIPT, [], cwd
                )
                self.assertTrue(records, "No client commands generated")
                selections = set()

                for record in records:
                    call = record["args"]
                    self.assertEqual(len(call), 9)
                    actual_script = (
                        Path(record["cwd"]) / call[0]
                    ).resolve()
                    self.assertEqual(
                        actual_script,
                        (OUTER_ROOT / CLIENT_SCRIPT).resolve(),
                    )
                    self.assertIn(call[1], ("train", "val", "test"))
                    self.assertTrue(call[2].isdigit())
                    for port in call[3:5]:
                        self.assertTrue(port.isdigit())
                        self.assertTrue(0 < int(port) < 65536)
                    self.assertTrue(call[5].isdigit())
                    self.assertTrue(call[6].isdigit())
                    self.assertTrue(call[7])
                    self.assertTrue(call[8].isdigit())

                    selection = (call[1], call[2], call[7], call[8])
                    self.assertNotIn(selection, selections)
                    selections.add(selection)

    def test_client_preserves_explicit_arguments(self):
        cases = (
            ("test", "99999", "19765", "19865", "2", "3",
             "beat_the_rotating_buzz", "1"),
            ("val", "94999", "20765", "20865", "1", "7",
             "push_moving_button_high_speed", "2"),
        )
        for cwd in (ROOT, self.directory):
            for case in cases:
                with self.subTest(cwd=cwd, case=case):
                    split, checkpoint, policy_port, world_port = case[:4]
                    gpu, episodes, task, round_number = case[4:]
                    records = self.run_script(
                        OUTER_ROOT / CLIENT_SCRIPT, case, cwd
                    )
                    self.assertEqual(len(records), 1)
                    record = records[0]
                    arguments = record["args"]
                    self.assertEqual(
                        arguments[:4],
                        [
                            "-a",
                            "python",
                            "-m",
                            "physmani_policy.evaluate",
                        ],
                    )
                    self.assertEqual(Path(record["cwd"]), ROOT)
                    self.assertEqual(record["gpu"], gpu)

                    expected = {
                        "--tasks": task,
                        "--num_episodes": episodes,
                        "--seed": "0",
                        "--action_dim": "8",
                        "--bool_policy_server": "1",
                        "--bool_world_server": "1",
                        "--policy_server_port": policy_port,
                        "--world_server_port": world_port,
                        "--bool_use_gating_and_adapter": "0",
                        "--test_model": "foresight_diffuser_actor_v6",
                        "--cameras": "front,8,16,36",
                        "--quaternion_format": "xyzw",
                        "--data_dir": "./data/rmt/physmani_bench/" + split,
                        "--checkpoint": (
                            "train_logs/physmani/"
                            "diffusion_multitask-C120-B18-lr1e-4-2-H3-DT100/"
                            "epoch_" + checkpoint + ".pth"
                        ),
                        "--output_file": (
                            str(OUTER_ROOT / "eval_logs/physmani_") + split
                            + "_ckpt" + checkpoint
                            + "_time5_camready_round" + round_number
                            + "/seed0/" + task + ".json"
                        ),
                    }
                    vis_dir = (
                        OUTER_ROOT / "eval_logs"
                        / ("physmani_" + split + "_ckpt" + checkpoint
                           + "_time5_camready_round" + round_number)
                        / "diffusion_multitask-C120-B18-lr1e-4-2-H3-DT100"
                        / "vis_evaluation"
                    )
                    self.assertIn("--vis_save_dir=" + str(vis_dir), arguments)
                    for flag, value in expected.items():
                        self.assertEqual(arguments.count(flag), 1, flag)
                        self.assertEqual(
                            arguments[arguments.index(flag) + 1],
                            value,
                            flag,
                        )


if __name__ == "__main__":
    unittest.main()
