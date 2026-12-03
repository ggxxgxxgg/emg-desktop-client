"""The selected Linux controller must reach the product's independent P2 worker."""

from __future__ import annotations

import queue
from pathlib import Path

import pytest

from emg_client.acceptance import cli, product
from emg_client.acceptance.evidence import AcceptanceFailure, EvidenceRun
from emg_client.acceptance.host_scan import host_bluetooth_snapshot
from emg_client.config.models import AppConfig, ConfigValidationError, EmgConfig
from emg_client.emg.ble_source import BleakGattTransport
from emg_client.platform_adapters.base import HostPlatform
from emg_client.platform_adapters.registry import get_platform_bundle
from emg_client.processes.p2_emg import P2EmgRuntime, build_emg_source_from_config


def test_controller_config_roundtrip_and_old_configs_keep_automatic_selection(tmp_path):
    config = AppConfig.from_dict({"emg": {"source_kind": "ble", "bluez_adapter": "hci1"}})
    config.save_json(tmp_path / "settings.json")
    assert AppConfig.load_json(tmp_path / "settings.json").emg.bluez_adapter == "hci1"
    assert AppConfig.from_dict({"emg": {"source_kind": "mock"}}).emg.bluez_adapter is None


@pytest.mark.parametrize("name", ["hci0:2048", "hci-1", "", 1])
def test_controller_config_rejects_links_and_invalid_names(name):
    with pytest.raises(ConfigValidationError, match="bluez_adapter"):
        EmgConfig(bluez_adapter=name).validate()


def test_selected_controller_reaches_p2_source_without_creating_native_clients(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Controller tests must never start BLE")

    monkeypatch.setattr("bleak.BleakScanner", forbidden)
    monkeypatch.setattr("bleak.BleakClient", forbidden)
    config = EmgConfig(source_kind="ble", bluez_adapter="hci1")
    source = build_emg_source_from_config(
        config, ble_adapter=get_platform_bundle(HostPlatform.LINUX).ble,
    )
    assert source.transport._bluez_adapter == "hci1"
    assert source.transport._loop is None
    assert source.transport._client is None


def test_changing_product_controller_replaces_transport_and_forgets_native_devices(monkeypatch):
    monkeypatch.setattr("emg_client.processes.p2_emg.get_platform_bundle",
                        lambda: get_platform_bundle(HostPlatform.LINUX))
    monkeypatch.setattr("bleak.BleakScanner", lambda *a, **k: pytest.fail("No native scan"))
    monkeypatch.setattr("bleak.BleakClient", lambda *a, **k: pytest.fail("No native client"))
    config = AppConfig()
    config.emg.source_kind = "ble"
    config.emg.bluez_adapter = "hci0"
    runtime = P2EmgRuntime(config, queue.Queue(), queue.Queue())
    first = runtime.source.transport
    runtime._ble_devices["old-native"] = object()
    closed = []
    monkeypatch.setattr(first, "close", lambda: closed.append(True))
    runtime._configure_source(EmgConfig(source_kind="ble", bluez_adapter="hci1"))
    assert runtime.source.transport is not first
    assert runtime.source.transport._bluez_adapter == "hci1"
    assert runtime._get_ble_transport() is runtime.source.transport
    assert not runtime._ble_devices
    assert closed == [True]
    second = runtime.source.transport
    runtime._configure_source(EmgConfig(source_kind="ble", bluez_adapter="hci1"))
    assert runtime.source.transport is second


def test_mock_with_controller_setting_never_builds_native_transport(monkeypatch):
    monkeypatch.setattr(BleakGattTransport, "__init__",
                        lambda *a, **k: pytest.fail("Mock must not create native transport"))
    config = AppConfig()
    config.emg.bluez_adapter = "hci1"
    runtime = P2EmgRuntime(config, queue.Queue(), queue.Queue())
    assert runtime.source.source_kind == "mock"


def test_product_cli_forwards_controller_without_invoking_link_suite(tmp_path, monkeypatch):
    captured = []
    monkeypatch.setattr(cli, "detect_host_platform", lambda: HostPlatform.LINUX)
    monkeypatch.setattr(cli, "host_bluetooth_snapshot", lambda: {})
    monkeypatch.setattr(cli, "LinkAcceptance", lambda *a, **k: pytest.fail("No repeated link run"))
    monkeypatch.setattr(product, "run_product", lambda evidence, **kwargs: captured.append(kwargs))
    assert cli.main(["--mode", "real", "--suite", "product", "--device-id",
                     "FA:05:9D:5C:23:C4", "--scan-adapter", "hci1", "--output-root",
                     str(tmp_path)]) == 0
    assert captured[0]["scan_adapter"] == "hci1"


@pytest.mark.parametrize("controller", ["hci0", "hci1"])
@pytest.mark.parametrize("failure", [None, "product", "cancel", "monitor"])
def test_product_hci_trace_covers_startup_failure_and_stops_after_workers(
    tmp_path, monkeypatch, controller, failure,
):
    events = []
    evidence = EvidenceRun(tmp_path, "real", {})

    class Monitor:
        def __init__(self, directory, adapter, seconds):
            assert adapter == controller
            assert 15 < seconds <= 1800
            self.ready = False
            self.path = directory / "hci-monitor.txt"
            self.result = {"ready": False}

        def start(self):
            events.append("monitor_start")
            if failure == "monitor":
                raise AcceptanceFailure("monitor_unavailable", "offline monitor failure")
            self.ready = True
            self.result["ready"] = True

        def stop(self):
            events.append("monitor_stop")
            self.result.update(stopped=True, exit_code=0)

    def run(evidence, **kwargs):
        assert kwargs["scan_adapter"] == controller
        assert kwargs["keep_open"] is False
        assert events == ["monitor_start"]
        try:
            events.append("product")
            if failure == "product":
                raise AcceptanceFailure("product_error", "failed to discover services")
            if failure == "cancel":
                raise KeyboardInterrupt()
        finally:
            events.append("workers_closed")

    monkeypatch.setattr(cli, "detect_host_platform", lambda: HostPlatform.LINUX)
    monkeypatch.setattr(cli, "host_bluetooth_snapshot", lambda: {})
    monkeypatch.setattr(cli, "EvidenceRun", lambda *a: evidence)
    monkeypatch.setattr(cli, "HciMonitor", Monitor)
    monkeypatch.setattr(cli, "LinkAcceptance", lambda *a, **k: pytest.fail("No link rerun"))
    monkeypatch.setattr(product, "run_product", run)
    code = cli.main(["--mode", "real", "--suite", "product", "--device-id",
                     "FA:05:9D:5C:23:C4", "--scan-adapter", controller, "--hci-monitor",
                     "--close-after-product", "--output-root", str(tmp_path)])
    assert code == (0 if failure is None else 130 if failure == "cancel" else 2)
    assert events == (["monitor_start", "monitor_stop"] if failure == "monitor" else
                      ["monitor_start", "product", "workers_closed", "monitor_stop"])
    assert evidence.report["hci_scope"] == "product_collection"
    if failure != "monitor":
        assert evidence.report["hci_analysis"]["classification"] == "product_trace_recorded"
    if failure == "product":
        assert evidence.report["outcome"] == "product_error"


@pytest.mark.parametrize("mode, close", [("mock", True), ("real", False)])
def test_product_hci_does_not_run_in_mock_or_unbounded_gui(tmp_path, mode, close):
    args = ["--mode", mode, "--suite", "product", "--device-id", "AA:BB:CC:DD:EE:01",
            "--hci-monitor", "--output-root", str(tmp_path)]
    if close:
        args.append("--close-after-product")
    with pytest.raises(SystemExit) as error:
        cli.main(args)
    assert error.value.code == 2
    assert not list(tmp_path.iterdir())


def test_host_inventory_lists_physical_controllers_without_brand_filter(tmp_path, monkeypatch):
    root = tmp_path / "class/bluetooth"
    for name in ("hci0", "hci1"):
        (root / name).mkdir(parents=True)
    # A Linux connection name contains a colon, which NTFS cannot use as a directory.
    glob = Path.glob
    monkeypatch.setattr(Path, "glob", lambda path, pattern:
                        iter([root / "hci0", root / "hci1", root / "hci0:2048"])
                        if path == root else glob(path, pattern))
    assert [row["name"] for row in host_bluetooth_snapshot(sysfs_root=tmp_path)["controllers"]] == [
        "hci0", "hci1",
    ]
