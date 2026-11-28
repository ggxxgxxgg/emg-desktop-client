"""Acceptance-only matched GATT boundary, with no FAD initialization or retries."""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

from emg_client.acceptance.evidence import AcceptanceFailure, write_json
from emg_client.emg.ble_source import (
    BleakEmgSource,
    BleakGattTransport,
    BleDiscoveredDevice,
    SimulatedBleGattTransport,
)
from emg_client.emg.contracts import BleConstants
from emg_client.platform_adapters.base import normalize_ble_device_id

SCAN_SECONDS = 20.0
CONNECT_SECONDS = 15.0
HOLD_SECONDS = 12.0
READ_SECONDS = 3.0
SERVICES = (BleConstants.SERVICE_UUID_PRIMARY, BleConstants.SERVICE_UUID_ALTERNATE)


def make_transport(options):
    if options["mode"] == "mock":
        return SimulatedBleGattTransport(discovered_devices=[BleDiscoveredDevice(
            normalize_ble_device_id(options["device_id"]), "gatt-probe-mock", -40,
            SERVICES[:1], raw_device=object(),
        )])
    if options["mode"] != "real":
        raise ValueError("Probe mode must be mock or real")
    return BleakGattTransport(bluez_adapter=options["adapter"])


class GattProbe:
    def __init__(self, options, transport):
        self.directory = Path(options["directory"])
        self.directory.mkdir(parents=True, exist_ok=True)
        self.transport = transport
        self.simulated = options["mode"] == "mock"
        if self.simulated and not isinstance(transport, SimulatedBleGattTransport):
            raise ValueError("Mock probe requires a simulated transport")
        self._virtual_seconds = 0.0
        self._lock = threading.RLock()
        self.stage = "scan"
        self.result = {
            "outcome": "running", "simulated": self.simulated,
            "device_id": normalize_ble_device_id(options["device_id"]),
            "adapter": options["adapter"], "pid": os.getpid(),
            "scan_seconds": SCAN_SECONDS, "connect_seconds": CONNECT_SECONDS,
            "hold_seconds": HOLD_SECONDS, "read_seconds": READ_SECONDS,
            "requested_services": list(SERVICES), "cleanup": {},
            "att_evidence": "simulated" if self.simulated else "pending_hci_review",
        }

    def event(self, name, details=None, **extra):
        with self._lock:
            row = {"event": name, "host_mono_ns": time.monotonic_ns(),
                   "utc": datetime.now(UTC).isoformat(), "pid": os.getpid(),
                   "thread_id": threading.get_ident(), "process_cpu_ns": time.process_time_ns(),
                   **(details or {}), **extra}
            with (self.directory / "gatt-timeline.jsonl").open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        if name == "scan_ready":
            print("模拟扫描已就绪（无真实蓝牙）" if self.simulated else
                  "扫描已就绪：请按需开启腕带广播；本轮仅检查 GATT，不采集。", flush=True)

    def now(self):
        return self._virtual_seconds if self.simulated else time.monotonic()

    def sleep(self, seconds):
        if self.simulated:
            self._virtual_seconds += seconds
        else:
            time.sleep(seconds)

    def check_cancelled(self):
        if (self.directory / "cancel-probe").exists():
            raise AcceptanceFailure("cancelled", "Operator cancelled the diagnostic")

    def scan_event(self, name, details):
        self.event(name, details)
        if name == "scan_finished":
            self.result["scan"] = details
            self.stage = "gatt"
        self.check_cancelled()

    def selected(self, device):
        if device is None or device.device_id != self.result["device_id"]:
            raise AcceptanceFailure("no_target", "Exact target was not discovered in 20 seconds")
        details = getattr(device.raw_device, "details", {})
        if isinstance(details, dict):
            if details.get("props", {}).get("Connected"):
                raise AcceptanceFailure("target_already_connected", "Target already connected")
            path = details.get("path")
            if path and not path.startswith(f"/org/bluez/{self.result['adapter']}/"):
                raise AcceptanceFailure(
                    "descriptor_mismatch", "Descriptor belongs to another adapter")
        self.result["device"] = device.scan_record()
        self.event("target_selected", self.result["device"],
                   descriptor_supplied=device.raw_device is not None)

    def after_connect(self, service, mtu):
        self.check_cancelled()
        if not self.transport.is_connected():
            raise AcceptanceFailure("gatt_connect_failed", "Link lost during service/MTU discovery")
        self.result.update(active_service_uuid=service, mtu=mtu,
                           mtu_details=self.transport.mtu_details)
        self.event("gatt_mtu_complete", service=service, mtu=mtu,
                   mtu_details=self.transport.mtu_details)
        self.stage = "hold"
        started = self.now()
        self.result["hold_started_utc"] = datetime.now(UTC).isoformat()
        self.event("hold_started", seconds=HOLD_SECONDS, simulated_clock=self.simulated)
        try:
            while self.now() - started < HOLD_SECONDS:
                self.check_cancelled()
                if not self.transport.is_connected():
                    raise AcceptanceFailure("hold_disconnected", "Disconnected during silent hold")
                self.sleep(min(0.05, HOLD_SECONDS - (self.now() - started)))
            self.check_cancelled()
            if not self.transport.is_connected():
                raise AcceptanceFailure("hold_disconnected", "Disconnected at end of silent hold")
        finally:
            self.result["hold_elapsed_seconds"] = self.now() - started
            self.result["hold_finished_utc"] = datetime.now(UTC).isoformat()
            self.event("hold_finished", elapsed_seconds=self.result["hold_elapsed_seconds"],
                       connected=self.transport.is_connected())
        self.stage = "read"
        self.result["read_started_utc"] = datetime.now(UTC).isoformat()
        self.event("read_started", timeout_s=READ_SECONDS, use_cached=False)
        try:
            reading = self.transport.read_gatt_probe(timeout_s=READ_SECONDS)
            self.check_cancelled()
            if reading is None:
                raise AcceptanceFailure(
                    "liveness_unavailable", "No readable Battery Level characteristic")
            if not self.transport.is_connected():
                raise ConnectionError("Link lost during fresh read")
            self.result["read"] = reading
        finally:
            self.result["read_finished_utc"] = datetime.now(UTC).isoformat()
            self.event("read_finished", read=self.result.get("read"))

    def execute(self, connect):
        loggers = [logging.getLogger(name) for name in
                   ("bleak", "dbus_fast", "asyncio", "emg_client.emg.ble_source")]
        levels = [logger.level for logger in loggers]
        handler = logging.FileHandler(self.directory / "gatt-backend.log", encoding="utf-8")
        handler.setFormatter(logging.Formatter(
            "%(asctime)s pid=%(process)d %(name)s %(levelname)s %(message)s"))
        previous = self.transport.diagnostic_callback
        self.transport.diagnostic_callback = self.event
        try:
            for logger in loggers:
                logger.addHandler(handler)
                logger.setLevel(logging.DEBUG)
            self.event("probe_started", self.result)
            self.check_cancelled()
            connect()
            self.result["outcome"] = "gatt_hold_completed"
        except BaseException as exc:
            if not isinstance(exc, (Exception, KeyboardInterrupt, EOFError)):
                raise
            self.result.update(
                outcome=("cancelled" if isinstance(exc, (KeyboardInterrupt, EOFError)) else
                         getattr(exc, "outcome", {
                             "scan": "scan_failed", "gatt": "gatt_connect_failed",
                             "hold": "hold_disconnected", "read": "liveness_read_failed",
                         }[self.stage])),
                failure_stage=self.stage, error_type=type(exc).__name__, error=str(exc),
            )
            self.event("probe_failed", self.result)
        finally:
            self.event("cleanup_started")
            try:
                self.transport.close()
                self.result["cleanup"] = {
                    "disconnected": not self.transport.is_connected(),
                    "async_errors": self.transport.async_errors,
                }
                if (self.transport.is_connected() or self.transport.async_errors) and self.result[
                    "outcome"
                ] == "gatt_hold_completed":
                    self.result["outcome"] = "cleanup_failed"
            except Exception as exc:
                self.result["cleanup"] = {"error": str(exc), "disconnected": False}
                if self.result["outcome"] == "gatt_hold_completed":
                    self.result["outcome"] = "cleanup_failed"
            self.event("cleanup_finished", self.result["cleanup"])
            self.transport.diagnostic_callback = previous
            for logger, level in zip(loggers, levels, strict=True):
                logger.removeHandler(handler)
                logger.setLevel(level)
            handler.close()
            write_json(self.directory / "gatt-probe.json", self.result)
        return self.result


def run_direct_probe(options, *, transport=None):
    transport = transport if transport is not None else make_transport(options)
    probe = GattProbe(options, transport)

    def connect():
        devices = transport.scan_devices(SCAN_SECONDS, device_id=probe.result["device_id"],
                                         on_event=probe.scan_event)
        selected = next((d for d in devices if d.device_id == probe.result["device_id"]), None)
        probe.selected(selected)
        service, mtu = transport.connect(
            selected.device_id, raw_device=selected.raw_device, timeout_s=CONNECT_SECONDS,
            services=SERVICES, disconnect_cb=lambda: probe.event("transport_disconnected"),
        )
        probe.after_connect(service, mtu)
    return probe.execute(connect)


def run_p2_probe(runtime, options, *, transport=None):
    """Use P2's normal selection/connect path, stopping inside Source before FAD2/cmd7."""
    if runtime.session_active or runtime.source.is_connected:
        raise RuntimeError("GATT diagnostic requires an idle, disconnected P2")
    if options["mode"] == "mock":
        if runtime.config.emg.source_kind != "mock":
            raise ValueError("Mock probe requires Mock product configuration")
        transport = transport if transport is not None else make_transport(options)
        runtime._source = BleakEmgSource(options["device_id"], transport=transport,
                                        source_kind="mock")
        runtime._ble_transport = transport
    else:
        runtime._configure_source(replace(
            runtime.config.emg, source_kind="ble", target_device_id=options["device_id"],
            bluez_adapter=options["adapter"],
        ))
        transport = runtime.source.transport
    runtime._ble_devices.clear()
    probe = GattProbe(options, transport)

    return probe.execute(lambda: runtime._connect_source(
        gatt_probe=probe.after_connect, scan_seconds=SCAN_SECONDS,
        on_scan_event=probe.scan_event, on_device_selected=probe.selected,
    ))
