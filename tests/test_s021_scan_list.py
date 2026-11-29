"""All observed BLE devices remain selectable; scanner state has a visible list and evidence."""

from __future__ import annotations

import queue

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommand, ControlCommandType, ProcessRole
from emg_client.emg.ble_source import BleDiscoveredDevice, SimulatedBleGattTransport
from emg_client.processes.p2_emg import P2EmgRuntime


def test_real_wristband_name_without_uuid_is_not_hidden(tmp_path):
    target = BleDiscoveredDevice("FA:05:9D:5C:23:C4", "CQUT BCI LowPower", -48, raw_device=object())
    transport = SimulatedBleGattTransport(discovered_devices=[target])
    config = AppConfig(data_root_dir=str(tmp_path))
    statuses = queue.Queue()
    runtime = P2EmgRuntime(config, queue.Queue(), statuses, ble_transport=transport)
    runtime.handle_command(
        ControlCommand(ControlCommandType.DISCOVER_DEVICES, ProcessRole.P2_EMG, "scan", {})
    )
    runtime._scan_thread.join(1)
    runtime.poll_device_scan()
    final = list(statuses.queue)[-1]
    assert [r["device_id"] for r in final.payload["devices"]] == [target.device_id]
    assert runtime._ble_devices[target.device_id].raw_device is target.raw_device
    runtime.handle_command(
        ControlCommand(ControlCommandType.SHUTDOWN, ProcessRole.P2_EMG, "shutdown", {})
    )


def run_scan(tmp_path, devices, *, fail=False):
    class Transport(SimulatedBleGattTransport):
        def discover(self, timeout_s):
            if fail:
                raise RuntimeError("test scanner failed")
            return super().discover(timeout_s)

    transport = Transport(discovered_devices=devices)
    statuses = queue.Queue()
    runtime = P2EmgRuntime(
        AppConfig(data_root_dir=str(tmp_path)), queue.Queue(), statuses, ble_transport=transport
    )
    try:
        runtime.handle_command(
            ControlCommand(ControlCommandType.DISCOVER_DEVICES, ProcessRole.P2_EMG, "scan", {})
        )
        runtime._scan_thread.join(1)
        runtime.poll_device_scan()
        return list(statuses.queue)[-1].payload
    finally:
        runtime.handle_command(
            ControlCommand(ControlCommandType.SHUTDOWN, ProcessRole.P2_EMG, "shutdown", {})
        )


def test_unknown_devices_empty_scan_and_failure_keep_distinct_evidence(tmp_path):
    import json
    from pathlib import Path

    rows = [
        BleDiscoveredDevice("AA:BB:CC:DD:EE:01", "CQUT BCI LowPower", -45),
        BleDiscoveredDevice("AA:BB:CC:DD:EE:02", "", -62),
    ]
    payload = run_scan(tmp_path, rows)
    assert payload["observed_count"] == 2 and payload["matched_count"] == 0
    assert payload["outcome"] == "no_recognized_wristband"
    assert all(row["recognition"] == "服务待验证" for row in payload["devices"])
    report = Path(payload["report_path"])
    assert json.loads(report.read_text())["observed_count"] == 2
    events = [
        json.loads(line) for line in report.with_name("events.jsonl").read_text().splitlines()
    ]
    assert any(e["event"] == "scan_ready" for e in events)
    assert sum(e["event"] == "scan_advertisement" for e in events) == 2
    empty = run_scan(tmp_path, [])
    assert empty["outcome"] == "no_advertisements"
    assert empty["report_path"] != payload["report_path"]
    assert json.loads(report.read_text())["observed_count"] == 2  # previous run preserved
    failed = run_scan(tmp_path, [], fail=True)
    assert failed["outcome"] == "error"
    assert "test scanner failed" in failed["error"]
    assert json.loads(Path(failed["report_path"]).read_text())["error"]


def test_identity_is_only_a_hint_and_partial_service_updates_promote_the_same_row(tmp_path):
    from emg_client.emg.contracts import BleConstants

    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.emg.target_device_id = "AA:BB:CC:DD:EE:02"
    transport = SimulatedBleGattTransport()
    runtime = P2EmgRuntime(cfg, queue.Queue(), queue.Queue(), ble_transport=transport)
    try:
        rows = runtime._scan_rows(
            [
                BleDiscoveredDevice("AA:BB:CC:DD:EE:01", "", -50),
                BleDiscoveredDevice("AA:BB:CC:DD:EE:02", "CQUT BCI LowPower", -70),
                BleDiscoveredDevice(
                    "AA:BB:CC:DD:EE:03", "New Firmware", -60, (BleConstants.SERVICE_UUID_PRIMARY,)
                ),
            ]
        )
        assert len(rows) == 3
        assert rows[-1]["is_candidate"] is False
        assert next(r for r in rows if r["device_id"].endswith("02"))["recognition"] == "已选设备"
        assert next(r for r in rows if r["device_id"].endswith("03"))["recognition"] == "腕带服务"
    finally:
        runtime.handle_command(
            ControlCommand(ControlCommandType.SHUTDOWN, ProcessRole.P2_EMG, "shutdown", {})
        )


def test_scanner_merges_service_packets_without_hiding_initial_unknown_device(
    tmp_path, monkeypatch
):
    from emg_client.emg.ble_source import BleakGattTransport
    from emg_client.emg.contracts import BleConstants
    from tests.test_s015_scan_diagnostics import advertisement, device, install_scanner

    raw = device(name="CQUT BCI LowPower")
    scanner = install_scanner(
        monkeypatch,
        [
            (raw, advertisement("CQUT BCI LowPower")),
            (raw, advertisement(uuids=(BleConstants.SERVICE_UUID_PRIMARY,))),
        ],
    )
    transport = BleakGattTransport()
    runtime = P2EmgRuntime(
        AppConfig(data_root_dir=str(tmp_path)),
        queue.Queue(),
        queue.Queue(),
        ble_transport=transport,
    )
    observed = []
    try:

        def progress(name, details):
            if name == "scan_advertisement":
                row = details["merged_device"]
                item = BleDiscoveredDevice(
                    row["device_id"], row["name"], row["rssi"], tuple(row["service_uuids"])
                )
                observed.extend(runtime._scan_rows([item]))

        final = transport.scan_devices(0.02, on_event=progress)
        assert len(observed) == 2
        assert not observed[0]["is_candidate"] and observed[1]["is_candidate"]
        assert observed[0]["device_id"] == observed[1]["device_id"]
        assert final[0].raw_device is raw and scanner.instance.stopped == 1
    finally:
        transport.close()


def test_scan_button_opens_list_selection_is_stable_and_close_cancels(tmp_path):
    from types import SimpleNamespace

    from PySide6.QtCore import QCoreApplication, QEvent
    from PySide6.QtWidgets import QApplication

    from emg_client.contracts.ipc import StatusEvent, StatusEventType
    from emg_client.gui.app import EmgMainWindow
    from emg_client.gui.controller import WorkbenchController

    app = QApplication.instance() or QApplication([])
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.emg.source_kind = "ble"
    requests = []

    def send(role, kind, payload=None, **kwargs):
        requests.append((role, kind, payload))
        return str(len(requests))

    window = EmgMainWindow(cfg)
    controller = WorkbenchController(
        window, SimpleNamespace(send_command=send), None, prepare_camera_on_start=False
    )
    controller._ready = True
    controller._refresh_controls()
    window.show()
    panel = window.ble_panel
    dialog = panel.scan_dialog
    try:
        panel.device_row.refresh.click()
        assert dialog.isVisible() and dialog.table.rowCount() == 0
        assert not dialog.connect_button.isEnabled()
        scan_id = controller._ble_scan_request
        rows = [
            {
                "device_id": "FA:05:9D:5C:23:C4",
                "name": "CQUT BCI LowPower",
                "rssi": -48,
                "recognition": "服务待验证",
                "is_candidate": False,
            }
        ]
        controller.handle_status(
            StatusEvent(
                StatusEventType.SCAN_PROGRESS,
                ProcessRole.P2_EMG,
                1,
                correlation_id=scan_id,
                payload={"devices": rows, "message": "收到1台"},
            )
        )
        assert dialog.table.rowCount() == 1
        dialog.table.selectRow(0)
        assert dialog.connect_button.isEnabled()
        panel.set_devices([{**rows[0], "rssi": -40, "recognition": "腕带服务"}])
        assert dialog.selected_id() == rows[0]["device_id"]
        assert dialog.table.item(0, 2).text() == "-40 dBm"
        dialog.connect_button.click()
        assert not dialog.isVisible()
        assert requests[-1][1] == ControlCommandType.CANCEL_DISCOVERY
        controller.handle_status(
            StatusEvent(
                StatusEventType.DEVICES_DISCOVERED,
                ProcessRole.P2_EMG,
                1,
                correlation_id=scan_id,
                payload={"devices": rows},
            )
        )
        assert requests[-1][1] == ControlCommandType.CONFIGURE_DEVICE
        assert requests[-1][2]["emg_config"]["target_device_id"] == rows[0]["device_id"]
        # Simulate rejected GATT service: the device stays visible; no fake connection.
        controller.handle_status(
            StatusEvent(
                StatusEventType.ERROR,
                ProcessRole.P2_EMG,
                1,
                correlation_id=str(len(requests)),
                payload={"error": "No wristband service", "is_connected": False},
            )
        )
        panel.device_row.refresh.click()
        assert dialog.isVisible() and dialog.table.rowCount() == 0
        scan_id = controller._ble_scan_request
        dialog.reject()
        assert requests[-1][1] == ControlCommandType.CANCEL_DISCOVERY
        controller.handle_status(
            StatusEvent(
                StatusEventType.DEVICES_DISCOVERED,
                ProcessRole.P2_EMG,
                1,
                correlation_id=scan_id,
                payload={"devices": [], "cancelled": True},
            )
        )
        assert not dialog.isVisible() and controller._ble_scan_request is None
        assert not panel.connection_ready
    finally:
        controller._ready = False
        window.close()
        controller._background.shutdown(wait=True)
        window.deleteLater()
        QCoreApplication.sendPostedEvents(window, QEvent.Type.DeferredDelete)
        app.processEvents()


def test_recording_failure_does_not_hide_devices(tmp_path):
    blocked_root = tmp_path / "not-a-directory"
    blocked_root.write_text("preserve me")
    payload = run_scan(blocked_root, [BleDiscoveredDevice("AA:BB:CC:DD:EE:01", "unknown", -60)])
    assert len(payload["devices"]) == 1
    assert payload["report_path"] is None and payload["evidence_error"]
    assert blocked_root.read_text() == "preserve me"


def test_unknown_list_entry_still_requires_wristband_gatt_services(tmp_path):
    from dataclasses import asdict

    from emg_client.contracts.ipc import StatusEventType

    target = BleDiscoveredDevice("AA:BB:CC:DD:EE:01", "Other device", -60)
    transport = SimulatedBleGattTransport(
        discovered_devices=[target], supported_service_uuid="not-a-wristband-service"
    )
    cfg = AppConfig(data_root_dir=str(tmp_path))
    cfg.emg.source_kind = "ble"
    cfg.emg.target_device_id = target.device_id
    statuses = queue.Queue()
    runtime = P2EmgRuntime(cfg, queue.Queue(), statuses, ble_transport=transport)
    try:
        runtime._ble_devices[target.device_id] = target
        runtime.handle_command(
            ControlCommand(
                ControlCommandType.CONFIGURE_DEVICE,
                ProcessRole.P2_EMG,
                "connect",
                {"connect": True, "emg_config": asdict(cfg.emg)},
            )
        )
        status = statuses.get_nowait()
        assert status.event_type == StatusEventType.ERROR
        assert not runtime.source.is_connected and not runtime.session_active
    finally:
        runtime.handle_command(
            ControlCommand(ControlCommandType.SHUTDOWN, ProcessRole.P2_EMG, "shutdown", {})
        )
