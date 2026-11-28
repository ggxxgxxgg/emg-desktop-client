"""SSH diagnostics use one direct GATT probe without GUI/camera/HTTP dependencies."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from emg_client.acceptance import gatt_diagnostic as cli


def test_direct_real_check_only_needs_b_identity_not_camera_config(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "host_bluetooth_snapshot", lambda: {
        "controllers": [{"name": "hci1", "usb_id": "33fa:0012"}],
    })
    def forbidden(*args, **kwargs):
        pytest.fail("Preflight must not open a transport, monitor or report")
    monkeypatch.setattr(cli, "HciMonitor", forbidden)
    monkeypatch.setattr(cli, "run_one", forbidden)
    monkeypatch.setattr(cli, "EvidenceRun", forbidden)
    assert cli.main(["--direct-only", "--mode", "real", "--check", "--adapter", "hci1",
                     "--expected-usb-id", "33fa:0012", "--device-id", "FA:05:9D:5C:23:C4",
                     "--output-root", str(tmp_path)]) == 0
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("direct", [False, True])
def test_model_requirement_remains_for_product_and_usb_identity_for_direct(direct, monkeypatch):
    monkeypatch.setattr(cli, "host_bluetooth_snapshot", lambda: {
        "controllers": [{"name": "hci0", "usb_id": "10d7:b012"}],
    })
    args = ["--mode", "real", "--check", "--device-id", "FA:05:9D:5C:23:C4"]
    if direct:
        args.extend(["--direct-only", "--expected-usb-id", "33fa:0012"])
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2


def test_direct_mock_cli_has_one_run_and_does_not_import_product_dependencies(tmp_path):
    script = tmp_path / "headless.py"
    script.write_text('''
import sys, importlib.abc
class Guard(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if any(fullname == name or fullname.startswith(name + ".") for name in (
            "httpx", "mediapipe", "PySide6", "emg_client.gui", "emg_client.acceptance.product"
        )):
            raise AssertionError("Direct diagnostic imported product dependency: " + fullname)
sys.meta_path.insert(0, Guard())
import bleak
from emg_client.emg.ble_source import BleakGattTransport
from emg_client.acceptance.host_scan import HciMonitor
def forbidden(*args, **kwargs):
    raise AssertionError("Mock opened native BLE/HCI")
bleak.BleakClient = forbidden
bleak.BleakScanner = forbidden
BleakGattTransport.__init__ = forbidden
HciMonitor.start = forbidden
from emg_client.acceptance.gatt_diagnostic import main
raise SystemExit(main())
''')
    repo = Path(__file__).resolve().parents[1]
    result = subprocess.run([sys.executable, str(script), "--direct-only", "--output-root",
                             str(tmp_path / "runs")], capture_output=True, text=True, timeout=20,
                            env={**os.environ, "PYTHONPATH": str(repo / "src")})
    assert result.returncode == 0, result.stdout + result.stderr
    (path,) = (tmp_path / "runs").glob("*/report.json")
    report = json.loads(path.read_text())
    assert report["config"]["order"] == ["L"]
    assert report["config"]["max_application_connect_calls"] == 1
    assert report["outcome"] == "gatt_hold_completed" and report["simulated"]
    assert not (path.parent / "product-settings.json").exists()
    assert "L/P" not in result.stdout
