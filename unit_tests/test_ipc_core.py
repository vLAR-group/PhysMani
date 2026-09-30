"""Regression tests for IPC payloads, transport and import boundaries."""

import subprocess
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from physmani_bench import ipc_core


class IPCUtilityTest(unittest.TestCase):

    def test_numpy_payload_round_trip(self):
        payload = {
            "rgb": np.arange(24, dtype=np.uint8).reshape(2, 4, 3),
            "action": np.arange(8, dtype=np.float32),
            "step": np.int64(3),
            "success": True,
        }

        restored = ipc_core.unpackb(
            ipc_core.Packer().pack(payload)
        )

        for key in ("rgb", "action"):
            with self.subTest(key=key):
                np.testing.assert_array_equal(
                    restored[key], payload[key]
                )
                self.assertEqual(
                    restored[key].dtype, payload[key].dtype
                )
                self.assertEqual(
                    restored[key].shape, payload[key].shape
                )

        self.assertIsInstance(restored["step"], np.int64)
        self.assertEqual(restored["step"], payload["step"])
        self.assertIs(restored["success"], True)

    def test_websocket_request_response_without_server(self):
        packer = ipc_core.Packer()
        request = {"observation": np.arange(4, dtype=np.float32)}
        response = {"action": np.arange(8, dtype=np.float32)}
        connection = Mock()
        connection.recv.side_effect = [
            packer.pack({"status": "ready"}),
            packer.pack(response),
            "simulated server error",
        ]

        with patch.object(
            ipc_core.websockets.sync.client,
            "connect",
            return_value=connection,
        ) as connect:
            client = ipc_core.WebsocketClientPolicy(
                host="localhost",
                port=8765,
            )
            result = client.infer(request)

            connect.assert_called_once_with(
                "ws://localhost:8765",
                compression=None,
                max_size=None,
            )
            connection.send.assert_called_once()

            sent = ipc_core.unpackb(
                connection.send.call_args[0][0]
            )
            np.testing.assert_array_equal(
                sent["observation"], request["observation"]
            )
            np.testing.assert_array_equal(
                result["action"], response["action"]
            )

            with self.assertRaisesRegex(
                RuntimeError, "simulated server error"
            ):
                client.infer(request)

    def test_clients_import_without_legacy_utilities_or_models(self):
        code = """
import sys

sys.modules["utils.utils_with_rlbench"] = None

import physmani_bench.ipc_core
import physmani_bench.policy_client
import physmani_bench.world_client
from physmani_bench import env, world_client

for name in (
    "get_cam_param",
    "get_cam_param_from_pkl",
    "convert_cam_param_to_gs_format",
):
    assert getattr(world_client, name) is getattr(env, name), name

forbidden = ("diffusers", "flash_attn", "dgl", "diffuser_actor")
loaded = sorted(
    name
    for name in sys.modules
    if any(
        name == package or name.startswith(package + ".")
        for package in forbidden
    )
)
assert not loaded, loaded
"""

        result = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=result.stdout + result.stderr,
        )


if __name__ == "__main__":
    unittest.main()
