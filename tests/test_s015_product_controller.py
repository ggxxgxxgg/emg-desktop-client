"""The selected Linux controller must reach the product's independent P2 worker."""

from __future__ import annotations

import queue

import pytest

from emg_client.acceptance import cli, product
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
