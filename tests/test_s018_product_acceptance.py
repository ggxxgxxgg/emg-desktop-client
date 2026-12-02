"""Verify the delivered CLI through actual spawned workers, with all BLE entrypoints forbidden."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path


def test_mock_cli_four_process_bundles_and_read_only_review(tmp_path):
    # sitecustomize is inherited by spawn, proving Mock never constructs native BLE in any worker.
    guard = tmp_path / "guard"
    guard.mkdir()
    (guard / "sitecustomize.py").write_text(
        "from emg_client.emg.ble_source import BleakGattTransport\n"
        "import bleak\n"
        "def forbidden(*args, **kwargs):\n"
        "    raise AssertionError('Mock process attempted native BLE')\n"
        "BleakGattTransport.__init__ = forbidden\n"
        "bleak.BleakScanner = forbidden\n"
        "bleak.BleakClient = forbidden\n",
        encoding="utf-8",
    )
    repo = Path(__file__).resolve().parents[1]
    env = dict(
        os.environ,
        QT_QPA_PLATFORM="offscreen",
        PYTHONPATH=os.pathsep.join((str(guard), str(repo / "src"))),
    )
    # Reproduce the operator's shell environment in every spawned process.
    # Offline collection must not construct the cloud HTTP client at startup.
    env["ALL_PROXY"] = "socks://127.0.0.1:7897/"
    env["all_proxy"] = "socks://127.0.0.1:7897/"
    output = tmp_path / "reports with spaces"
    command = [
        sys.executable,
        str(repo / "scripts/ble_acceptance.py"),
        "--mode",
        "mock",
        "--suite",
        "all",
        "--tick-unit",
        "us",
        "--duration-seconds",
        "6",
        "--restart-seconds",
        "0.1",
        "--stop-seconds",
        "0.1",
        "--recovery-seconds",
        "10",
        "--output-root",
        str(output),
    ]
    if sys.platform.startswith("linux"):
        command.extend(["--scan-adapter", "hci1"])
    result = subprocess.run(
        command, cwd=tmp_path, env=env, capture_output=True, text=True, timeout=100, check=False
    )
    (report_path,) = output.glob("*/report.json")
    report = json.loads(report_path.read_text())
    assert result.returncode == 0, (result.stdout, result.stderr, report["errors"])
    assert report["outcome"] == "completed" and report["simulated"]
    assert report["product_config"]["emg"]["tick_unit"] == "us"
    if sys.platform.startswith("linux"):
        assert report["product_config"]["emg"]["bluez_adapter"] == "hci1"
    assert len(report["artifacts"]) == 3
    assert [a["manifest"]["mode"] for a in report["artifacts"]] == [
        "continuous",
        "discrete",
        "discrete",
    ]
    for artifact in report["artifacts"]:
        assert all(artifact["checks"].values())
        assert 0 < artifact["csv_rows"]["emg.csv"] < artifact["csv_rows"]["emg_raw.csv"]
        assert artifact["csv_rows"]["emg_timing.csv"] == artifact["csv_rows"]["emg_raw.csv"]
        assert artifact["quality"]["source_kind"] == "mock"
        assert artifact["quality"]["emg_quality_metrics"]["tick_unit"] == "us"
        if artifact["manifest"]["mode"] == "discrete":
            # Synthetic hands stay still. Both no-motion trials are in quality, not event rows.
            assert artifact["csv_rows"]["events.csv"] == 0
            assert artifact["quality"]["discrete_status_counts"] == {"timeout_no_motion": 2}
    product_phases = [p for p in report["phases"] if "p2_enqueued_delta" in p]
    assert len(product_phases) == 3
    for phase in product_phases:
        assert phase["p2_enqueued_delta"] == phase["p4_consumed_delta"] > 0
        assert phase["p2_standardized_delta"] == phase["p4_standardized_delta"] > 0
        if sys.platform.startswith("linux"):
            assert phase["p2_start"]["bluez_adapter"] == "hci1"
    assert report["cleanup"]["workers"] == {"P2-EMG": 0, "P3-VISION": 0, "P4-STORAGE": 0}
    assert list((report_path.parent / "process-logs").glob("*.log"))
    review = subprocess.run(
        [
            sys.executable,
            str(repo / "scripts/ble_acceptance.py"),
            "--review-run",
            str(report_path.parent),
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert review.returncode == 0, review.stderr
    (reviewed_path,) = report_path.parent.glob("review-*.json")
    reviewed = json.loads(reviewed_path.read_text())
    assert len(reviewed["artifacts"]) == 3 and reviewed["upload_jobs"] == []
    assert reviewed["platform_validation"] == "not_run"


    missing = Path(report["artifacts"][0]["path"])
    missing.rename(missing.with_suffix(".backup"))
    review_missing = subprocess.run(
        [sys.executable, str(repo / "scripts/ble_acceptance.py"), "--review-run",
         str(report_path.parent)],
        cwd=tmp_path, env=env, capture_output=True, text=True, timeout=20, check=False,
    )
    assert review_missing.returncode == 2
    review_path = sorted(report_path.parent.glob("review-*.json"))[-1]
    failed = json.loads(review_path.read_text())["artifacts"][-1]
    assert failed["path"] == str(missing)
    assert failed["checks"] == {"bundle_readable": False}
