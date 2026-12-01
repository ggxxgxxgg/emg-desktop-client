"""Offscreen PySide6 GUI smoke tests."""

from __future__ import annotations

import os

import pytest

from emg_client.__main__ import main
from emg_client.config import AppConfig
from emg_client.contracts.ipc import ProcessRole
from emg_client.gui import app as gui_app
from emg_client.gui import run_offscreen_smoke
from emg_client.processes.supervisor import WORKER_ROLES, ProcessSupervisor


def test_pyside6_offscreen_window_smoke() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    cfg = AppConfig()
    result = run_offscreen_smoke(config=cfg)
    assert "EMG Desktop Acquisition Client" in str(result["window_title"])
    assert result["theme"] == "light"
    assert result["is_visible"] is True


def test_cli_headless_smoke_entrypoint() -> None:
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    rc = main(["--headless-smoke"])
    assert rc == 0


@pytest.fixture
def stub_headless_smoke(monkeypatch):
    monkeypatch.setattr(
        gui_app, "run_offscreen_smoke", lambda config: {"platform_name": "offscreen"}
    )
    monkeypatch.setattr(ProcessSupervisor, "__init__", lambda self, config: None)


@pytest.mark.parametrize(
    "failure", ["nonzero_exit", "missing_pong", "missing_exit", "missing_worker"],
)
def test_cli_headless_smoke_reports_worker_failure(
    monkeypatch, stub_headless_smoke, failure,
) -> None:
    pids = dict.fromkeys(WORKER_ROLES, 42)
    pongs = dict.fromkeys(WORKER_ROLES)
    exits = dict.fromkeys(WORKER_ROLES, 0)
    if failure == "nonzero_exit":
        exits[ProcessRole.P2_EMG] = 1
    elif failure == "missing_pong":
        pongs.pop(ProcessRole.P2_EMG)
    elif failure == "missing_exit":
        exits.pop(ProcessRole.P2_EMG)
    else:
        pids.pop(ProcessRole.P2_EMG)
        pongs.pop(ProcessRole.P2_EMG)
        exits.pop(ProcessRole.P2_EMG)
    monkeypatch.setattr(ProcessSupervisor, "start_all", lambda self: pids)
    monkeypatch.setattr(ProcessSupervisor, "ping_all", lambda self: pongs)
    monkeypatch.setattr(ProcessSupervisor, "shutdown_all", lambda self: exits)

    assert main(["--headless-smoke"]) == 1


def test_cli_headless_smoke_cleans_up_after_ping_fails(monkeypatch, stub_headless_smoke) -> None:
    cleaned_up = []

    def ping(self):
        raise TimeoutError("P2 did not respond")

    def shutdown(self):
        cleaned_up.append(True)

    monkeypatch.setattr(ProcessSupervisor, "start_all", lambda self: {})
    monkeypatch.setattr(ProcessSupervisor, "ping_all", ping)
    monkeypatch.setattr(ProcessSupervisor, "shutdown_all", shutdown)

    with pytest.raises(TimeoutError, match="P2 did not respond"):
        main(["--headless-smoke"])

    assert cleaned_up == [True]
