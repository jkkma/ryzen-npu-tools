"""Exercise deferred model installation with synthetic files, never the real FLM or network."""

from contextlib import redirect_stdout
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch


APP = Path(__file__).resolve().parents[1] / "copilot/defer_model.py"
SPEC = importlib.util.spec_from_file_location("defer_model", APP)
model = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(model)


class NetworkTests(unittest.TestCase):
    def setUp(self):
        self.nm = SimpleNamespace(
            Metered=SimpleNamespace(NO=2, GUESS_NO=4),
            State=SimpleNamespace(CONNECTED_GLOBAL=70),
            ConnectivityState=SimpleNamespace(FULL=4),
            ActiveConnectionState=SimpleNamespace(ACTIVATED=2),
            DeviceState=SimpleNamespace(ACTIVATED=100),
            DeviceType=SimpleNamespace(WIFI=2, ETHERNET=1),
        )
        self.device = Mock()
        self.device.get_iface.return_value = "wlan0"
        self.device.get_driver.return_value = "mt7921e"
        self.device.get_metered.return_value = 4
        self.device.get_state.return_value = 100
        self.device.get_device_type.return_value = 2
        self.connection = Mock()
        self.connection.get_path.return_value = "/test/1"
        self.connection.get_default.return_value = True
        self.connection.get_default6.return_value = False
        self.connection.get_state.return_value = 2
        self.connection.get_devices.return_value = [self.device]
        self.connection.get_vpn.return_value = False
        self.client = Mock()
        self.client.get_nm_running.return_value = True
        self.client.get_metered.return_value = 2
        self.client.get_state.return_value = 70
        self.client.get_connectivity.return_value = 4
        self.client.get_primary_connection.return_value = self.connection
        self.client.get_active_connections.return_value = [self.connection]

    def test_only_unmetered_routes_qualify(self):
        for overall in range(5):
            for device in range(5):
                with self.subTest(overall=overall, device=device):
                    self.client.get_metered.return_value = overall
                    self.device.get_metered.return_value = device
                    self.assertEqual(bool(model.allowed_route(self.client, self.nm)),
                                     overall in (2, 4) and device in (2, 4))

    def test_unknown_or_usb_tether_is_rejected_even_when_marked_unmetered(self):
        self.device.get_device_type.return_value = 1
        for driver in ("cdc_ncm", "rndis_host", "ipheth", None, "unknown"):
            self.device.get_driver.return_value = driver
            self.assertIsNone(model.allowed_route(self.client, self.nm))
        self.device.get_driver.return_value = "igc"
        self.assertTrue(model.allowed_route(self.client, self.nm))

    def test_offline_vpn_captive_and_ambiguous_routes_fail_closed(self):
        for target, method, value in (
            (self.client, "get_primary_connection", None),
            (self.client, "get_nm_running", False),
            (self.client, "get_connectivity", 2),
            (self.connection, "get_vpn", True),
            (self.connection, "get_default", False),
            (self.connection, "get_devices", []),
            (self.device, "get_device_type", 8),
        ):
            with self.subTest(method=method), patch.object(target, method, return_value=value):
                self.assertIsNone(model.allowed_route(self.client, self.nm))

        second = Mock()
        second.get_default.return_value = False
        second.get_default6.return_value = True
        second.get_state.return_value = 2
        second.get_vpn.return_value = False
        second.get_devices.return_value = [self.device, self.device]
        self.client.get_active_connections.return_value.append(second)
        self.assertIsNone(model.allowed_route(self.client, self.nm))


class DownloadTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        base = Path(temporary.name)
        self.enterContext(patch.dict(os.environ, {"FLM_MODEL_PATH": str(base)}))
        self.enterContext(patch.multiple(model, STATE=base, VERIFIED=base / "stamp",
                                         CATALOG=base / "catalog.json", FLM=base / "no-flm"))
        self.network = self.enterContext(patch.object(model, "network"))
        self.net = self.network.return_value
        self.net.return_value = None
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.folder = model.model_dir()
        self.folder.mkdir(parents=True)
        entries = []
        for name in model.FILES:
            data = name.encode()
            (self.folder / name).write_bytes(data)
            item = {"path": name, "size": len(data)}
            if name.endswith(".q4nx"):
                item["lfs"] = {"oid": hashlib.sha256(data).hexdigest()}
            else:
                item["oid"] = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            entries.append(item)
        model.CATALOG.write_text(json.dumps({model.TAG: entries}))
        self.weight = self.folder / "model.q4nx"

    def test_partial_status_and_ineligible_route_never_start_flm(self):
        self.weight.rename(self.folder / "model.q4nx.part")
        with patch.object(model.subprocess, "Popen") as launch:
            model.status()
            self.assertFalse(model.attempt())
            launch.assert_not_called()
        self.assertIn("unverified", self.output.getvalue())
        self.assertIn("Waiting for an unmetered connection", self.output.getvalue())
        self.assertFalse(model.is_verified())

    def test_route_change_before_and_during_pull(self):
        with patch.object(model.subprocess, "Popen") as launch:
            self.assertFalse(model.download(lambda: None, "original"))
            launch.assert_not_called()
            process = launch.return_value.__enter__.return_value
            process.poll.return_value = None
            route = Mock(side_effect=["original", "other"])
            self.assertFalse(model.download(route, "original"))
            self.assertEqual(launch.call_args.args[0], [model.FLM, "pull", model.TAG])
            process.terminate.assert_called_once()
            process.wait.assert_called_once_with(timeout=2)

    def test_real_child_stops_and_preserves_partial_when_connection_changes(self):
        part = self.folder / "model.q4nx.part"
        self.weight.unlink()
        model.FLM.write_text(
            "#!/usr/bin/python3\n"
            "import sys, time\n"
            "from pathlib import Path\n"
            "assert sys.argv[1:] == ['pull', 'gemma4-it:12b']\n"
            f"Path({str(part)!r}).write_bytes(b'partial')\n"
            "time.sleep(3)\n"
            "raise SystemExit(1)\n"
        )
        model.FLM.chmod(0o700)
        self.assertFalse(model.download(lambda: None if part.exists() else "ok", "ok"))
        self.assertEqual(part.read_bytes(), b"partial")
        self.assertFalse(model.is_verified())

    def test_no_space_prevents_transfer(self):
        self.weight.unlink()
        self.net.return_value = "eligible"
        with (
            patch.object(model.shutil, "disk_usage", return_value=SimpleNamespace(free=20)),
            patch.object(model, "download") as download,
        ):
            with self.assertRaisesRegex(RuntimeError, "disk space"):
                model.attempt()
            download.assert_not_called()

    def test_installed_files_verified_offline_and_replacement_invalidates_stamp(self):
        self.assertFalse(model.is_verified())
        self.assertTrue(model.attempt())
        self.assertTrue(model.is_verified())
        self.network.assert_not_called()
        with patch.object(model, "verify") as verify:
            self.assertTrue(model.attempt())
            verify.assert_not_called()
        self.weight.unlink()
        self.weight.write_bytes(b"x" * len(self.weight.name))
        self.assertFalse(model.is_verified())
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            model.attempt()
        self.assertFalse(model.is_verified())

    def test_checksum_disagreement_does_not_publish_readiness(self):
        path = self.folder / "config.json"
        path.write_bytes(b"?" * path.stat().st_size)
        with self.assertRaisesRegex(ValueError, "checksum mismatch"):
            model.attempt()
        self.assertFalse(model.VERIFIED.exists())

    def test_resume_then_disable_timer_once_all_files_verify(self):
        part = self.folder / "model.q4nx.part"
        self.weight.rename(part)
        self.net.return_value = "eligible"
        with (
            patch.object(model.sys, "argv", [str(APP), "run"]),
            patch.object(model, "download", side_effect=lambda *_: part.rename(self.weight)),
            patch.object(model.subprocess, "run") as run,
            patch.object(model.shutil, "disk_usage", return_value=SimpleNamespace(free=2**33)),
        ):
            self.assertEqual(model.main(), 0)
            run.assert_called_once_with(
                ["systemctl", "--user", "disable", "--now", model.TIMER], check=True)
        self.assertTrue(model.is_verified())

    def test_local_lock_prevents_duplicate_downloads(self):
        with (
            (model.STATE / "gemma4-12b.lock").open("a") as lock,
            patch.object(model.sys, "argv", [str(APP), "run"]),
            patch.object(model, "attempt") as attempt,
        ):
            model.fcntl.flock(lock, model.fcntl.LOCK_EX)
            self.assertEqual(model.main(), 0)
            attempt.assert_not_called()


if __name__ == "__main__":
    unittest.main()
