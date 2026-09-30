"""Verify world server entrypoints without starting a real server."""

import os
from pathlib import Path
import subprocess
import sys
import tempfile
import textwrap
import unittest


ROOT = Path(__file__).resolve().parents[1]

PROBE = textwrap.dedent("""
    import os
    from pathlib import Path
    import runpy
    import sys
    from unittest.mock import patch

    import torch

    from physmani_bench import ipc_core
    from physmani_wm import world_model

    entry = sys.argv[1]
    expected_root = Path(sys.argv[2])
    sys.argv = [entry, "--host", "127.0.0.1", "--port", "18866"]

    # These settings affect only this disposable subprocess.
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.backends.cudnn.benchmark = False

    with patch.object(ipc_core, "WebsocketPolicyServer") as transport:
        with patch.object(world_model, "WorldModel") as model:
            with patch.object(
                torch, "use_deterministic_algorithms"
            ) as deterministic:
                with patch.object(
                    torch, "set_float32_matmul_precision"
                ) as precision:
                    runpy.run_module(
                        entry,
                        run_name="__main__",
                        alter_sys=True,
                    )

    transport.assert_called_once()
    args, kwargs = transport.call_args
    assert len(args) == 1
    assert kwargs == {"host": "127.0.0.1", "port": 18866}

    policy = args[0]
    assert type(policy).__name__ == "WorldModelServer"
    assert policy._world_model is None
    assert policy._initialized is False

    actual_root = policy._handle_init.__globals__["PROJECT_ROOT"]
    assert actual_root.resolve() == expected_root.resolve()

    model.assert_not_called()
    transport.return_value.serve_forever.assert_called_once_with()
    deterministic.assert_called_once_with(False)
    precision.assert_called_once_with("medium")
    assert torch.backends.cudnn.benchmark is True
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ

    print("WORLD_SERVER_DRY_START_PASS")
""")


class WorldServerLauncherTest(unittest.TestCase):
    def test_packaged_entrypoint_preserves_startup(self):
        environment = os.environ.copy()
        existing = environment.get("PYTHONPATH")
        environment["PYTHONPATH"] = str(ROOT)
        if existing:
            environment["PYTHONPATH"] += os.pathsep + existing
        environment["PYTHONDONTWRITEBYTECODE"] = "1"
        environment["PHYSMANI_PROJECT_ROOT"] = str(ROOT)

        with tempfile.TemporaryDirectory(
            prefix="physmani-world-server-test-"
        ) as directory:
            entry = "physmani_wm.world_server"
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    PROBE,
                    entry,
                    str(ROOT),
                ],
                cwd=directory,
                env=environment,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(
                result.returncode,
                0,
                msg=result.stdout + result.stderr,
            )
            self.assertIn(
                "WORLD_SERVER_DRY_START_PASS",
                result.stdout,
            )


if __name__ == "__main__":
    unittest.main(verbosity=2)