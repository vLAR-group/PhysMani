"""Verify the packaged policy launcher without opening a socket."""

from pathlib import Path
import subprocess
import sys
import unittest


ROOT = Path(__file__).resolve().parents[1]

PROBE = """
import os
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

from physmani_bench import ipc_core

os.environ["PHYSMANI_PROJECT_ROOT"] = sys.argv[1]
expected_root = Path(sys.argv[1]).resolve()
sys.argv = [
    "physmani_policy.server",
    "--host", "127.0.0.1",
    "--port", "18865",
]

with patch.object(ipc_core, "WebsocketPolicyServer") as transport:
    namespace = runpy.run_module(
        "physmani_policy.server",
        run_name="__main__",
        alter_sys=True,
    )

transport.assert_called_once()
args, kwargs = transport.call_args
assert len(args) == 1
assert type(args[0]) is namespace["PolicyServer"]
assert kwargs == {"host": "127.0.0.1", "port": 18865}
assert namespace["PROJECT_ROOT"].resolve() == expected_root
transport.return_value.serve_forever.assert_called_once_with()

blocked = ("utils", "datasets_module", "diffuser_actor", "online_evaluation_rlbench")
loaded = sorted(
    name for name in sys.modules
    if name.split(".")[0] in blocked
)
assert not loaded, loaded
print("POLICY_SERVER_DRY_START_PASS")
"""


class PolicyServerLauncherTest(unittest.TestCase):
    def test_packaged_entrypoint_preserves_root_and_launcher(self):
        result = subprocess.run(
            [sys.executable, "-c", PROBE, str(ROOT)],
            cwd=ROOT,
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        self.assertEqual(
            result.returncode, 0,
            msg=result.stdout + result.stderr,
        )
        self.assertIn("POLICY_SERVER_DRY_START_PASS", result.stdout)


if __name__ == "__main__":
    unittest.main()
