"""Read-only Linux host snapshots and bounded, explicitly requested btmon capture.

The operator authorizes sudo in their terminal. Only the installed btmon and
timeout binaries run elevated; the Python client, scanner and reports retain
the operator's identity. No controller resets, service changes or driver writes.
"""

from __future__ import annotations

import os
import platform
import re
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from emg_client.acceptance.evidence import AcceptanceFailure
from emg_client.platform_adapters.clock import host_monotonic_ns


def _read(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8").strip()
    except OSError:
        return None


def host_bluetooth_snapshot(*, sysfs_root: Path = Path("/sys")) -> dict[str, Any]:
    """Read existing sysfs metadata; do not open Bluetooth sockets or D-Bus connections."""
    controllers = []
    for path in sorted((sysfs_root / "class/bluetooth").glob("hci*")):
        if not re.fullmatch(r"hci\d+", path.name):
            continue  # hciN:handle is a connection, not another controller.
        row: dict[str, Any] = {"name": path.name, "sysfs_path": str(path.resolve())}
        usb = (path / "device").resolve()
        for ancestor in [usb, *list(usb.parents)[:5]]:
            vendor, product = _read(ancestor / "idVendor"), _read(ancestor / "idProduct")
            if vendor and product:
                row.update(
                    usb_id=f"{vendor}:{product}",
                    usb_manufacturer=_read(ancestor / "manufacturer"),
                    usb_product=_read(ancestor / "product"),
                )
                break
        controllers.append(row)
    rfkill = []
    for path in sorted((sysfs_root / "class/rfkill").glob("rfkill*")):
        if _read(path / "type") == "bluetooth":
            rfkill.append({key: _read(path / key) for key in ("name", "type", "soft", "hard")})
    return {
        "kernel": platform.release(),
        "controllers": controllers,
        "rfkill": rfkill,
        "btusb_srcversion": _read(sysfs_root / "module/btusb/srcversion"),
    }


class HciMonitor:
    """Own one passive monitor with an independent timeout even if the client is interrupted."""

    def __init__(self, directory: Path, controller: str, capture_seconds: float):
        if not re.fullmatch(r"hci\d+", controller):
            raise ValueError("Controller must be hci followed by a number")
        self.directory = directory
        self.controller = controller
        # CLI durations are bounded; link combines scan/stable/stop/restart budgets.
        # Keep an independent finite bound even if the parent is interrupted.
        self.duration = min(1800, int(capture_seconds) + 20)
        self.path = directory / "hci-monitor.txt"
        self.trace = directory / "hci-monitor.btsnoop"
        self.process: subprocess.Popen | None = None
        self.output = None
        self.ready = False
        self.result: dict[str, Any] = {"controller": controller, "ready": False}

    def start(self, *, ready_timeout: float = 5.0) -> None:
        # Precreate files as the operator so root btmon does not leave root-owned artifacts.
        self.trace.touch(mode=0o600, exist_ok=False)
        self.output = self.path.open("x", encoding="utf-8")
        command = [
            "/usr/bin/sudo",
            "-n",
            "/usr/bin/timeout",
            "--signal=TERM",
            "--kill-after=2s",
            f"{self.duration}s",
            "/usr/bin/stdbuf",
            "-oL",
            "-eL",
            "/usr/bin/btmon",
            "--index",
            self.controller,
            "--date",
            "--no-pager",
            "--columns",
            "240",
            "--color",
            "never",
            "--write",
            str(self.trace),
        ]
        self.result["command"] = command
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.DEVNULL,
                stdout=self.output,
                stderr=subprocess.STDOUT,
                env={**os.environ, "LC_ALL": "C"},
                # Keep the operator's terminal session: sudo -v caches a tty-scoped ticket.
                start_new_session=False,
            )
            deadline = time.monotonic() + ready_timeout
            while time.monotonic() < deadline:
                if self.process.poll() is not None:
                    break
                with self.path.open(encoding="utf-8", errors="replace") as stream:
                    prefix = stream.read(65536)
                # The banner precedes socket setup. A controller index event proves the
                # monitor socket is receiving metadata before the application starts scanning.
                if re.search(rf"(?:New Index|Index Info):.*\b{self.controller}\b", prefix):
                    self.ready = True
                    self.result.update(ready=True, started_mono_ns=host_monotonic_ns())
                    return
                time.sleep(0.05)
            raise AcceptanceFailure(
                "monitor_unavailable",
                "HCI monitor did not become ready; inspect hci-monitor.txt. "
                "Run sudo -v in the same terminal before --hci-monitor.",
            )
        except BaseException:
            self.stop()
            raise

    def stop(self) -> None:
        if self.result.get("stopped"):
            return
        try:
            if self.process is not None:
                if self.process.poll() is None:
                    self.process.send_signal(signal.SIGINT)
                self.result["exit_code"] = self.process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired) as exc:
            # timeout remains the independent upper bound; do not kill unrelated processes.
            self.result["cleanup_error"] = str(exc)
        finally:
            if self.output is not None:
                self.output.close()
                self.output = None
            self.result["stopped"] = self.process is None or self.process.poll() is not None
            self.result["finished_mono_ns"] = host_monotonic_ns()


_SCAN_COMMAND = re.compile(r"LE Set (?:Extended )?Scan (?:Parameters|Enable)")
_STATUS = re.compile(r"Status: (.*?) \(0x([0-9a-fA-F]{2})\)")


def inspect_hci_trace(
    path: Path, *, application_advertisements: int, controller: str
) -> dict[str, Any]:
    """Summarize btmon text conservatively; retain original trace for deeper interpretation."""
    responses = []
    advertisements = 0
    enabled = False
    pending: dict[str, list[bool]] = {}

    def consume(block: list[str]) -> None:
        nonlocal advertisements, enabled
        text = "\n".join(block)
        header = block[0] if block else ""
        indexes = re.findall(r"\[(hci\d+)\]", header)
        if indexes and controller not in indexes:
            return
        if re.search(r"\bLE (?:Extended )?Advertising Report \(", text):
            advertisements += 1
        match = _SCAN_COMMAND.search(text)
        if match is None:
            return
        command = match.group()
        if "< HCI Command:" in header:
            is_enable = bool(re.search(r"(?:Scanning|Extended scan): Enabled", text, re.I))
            pending.setdefault(command, []).append(is_enable)
        elif "> HCI Event: Command" in header:
            status = _STATUS.search(text)
            if status:
                requested_enable = (
                    pending.get(command, []).pop(0) if pending.get(command) else False
                )
                code = int(status[2], 16)
                responses.append(
                    {
                        "command": command,
                        "status": status[1],
                        "status_code": code,
                        "enable_requested": requested_enable,
                    }
                )
                if requested_enable and code == 0 and "Command Complete" in header:
                    enabled = True

    try:
        with path.open(encoding="utf-8", errors="replace") as stream:
            block: list[str] = []
            for line in stream:
                if re.match(r"^[<>=@*] ", line):
                    consume(block)
                    block = []
                block.append(line.rstrip())
            consume(block)
    except OSError as exc:
        return {"classification": "trace_unavailable", "error": str(exc)}
    failures = [response for response in responses if response["status_code"] != 0]
    if application_advertisements:
        classification = "application_received_advertisements"
    elif advertisements:
        classification = "hci_reports_without_application_callbacks"
    elif failures:
        classification = "controller_rejected_scan"
    elif enabled:
        classification = "controller_enabled_without_advertisements"
    else:
        classification = "scan_enable_not_confirmed"
    return {
        "classification": classification,
        "controller": controller,
        "scan_enable_confirmed": enabled,
        "hci_advertising_reports": advertisements,
        "application_advertisements": application_advertisements,
        "scan_responses": responses,
        "scan_failures": failures,
        "scope": "host/controller observation; does not prove wristband failure",
    }
