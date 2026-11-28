"""Operator-run L then P comparison. Failure or incomplete evidence stops the batch."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

from emg_client.acceptance.evidence import EvidenceRun, write_json
from emg_client.acceptance.gatt_probe import run_direct_probe
from emg_client.acceptance.gatt_trace import extract_trace
from emg_client.acceptance.host_scan import HciMonitor, host_bluetooth_snapshot
from emg_client.config.models import AppConfig
from emg_client.platform_adapters.base import normalize_ble_device_id


def preflight(args):
    config = AppConfig.load_json(args.config) if args.config else AppConfig()
    config.validate()
    snapshot = host_bluetooth_snapshot() if args.mode == "real" else {"simulated": True}
    if args.mode == "real":
        if not re.fullmatch(r"hci\d+", args.adapter):
            raise ValueError("Select an explicit hciN controller")
        matches = [item for item in snapshot["controllers"] if item["name"] == args.adapter]
        if len(matches) != 1:
            raise ValueError("Selected physical controller does not exist")
        if args.expected_usb_id and matches[0].get("usb_id") != args.expected_usb_id:
            raise ValueError("Controller USB identity differs from --expected-usb-id")
        if not args.direct_only and (
            args.config is None or not Path(config.vision.model_asset_path).is_file()
        ):
            raise ValueError("Real product probe requires a config with an existing model asset")
        snapshot["selected_controller"] = matches[0]
        snapshot["visible_connection_entries"] = sorted(
            path.name for path in Path("/sys/class/bluetooth").glob(args.adapter + ":*"))
    return {"mode": args.mode, "device_id": normalize_ble_device_id(args.device_id),
            "adapter": args.adapter, "config": str(args.config) if args.config else None,
            "host": snapshot, "scan_seconds": 20, "connect_seconds": 15,
            "hold_seconds": 12, "read_seconds": 3, "hci_limit_seconds": 120,
            "max_application_connect_calls": 1 if args.direct_only else 2,
            "order": ["L"] if args.direct_only else ["L", "P"],
            "backend_retries": "Bleak may retry internally; multiple HCI Creates are incomparable"}


def run_one(route, args, conditions):
    evidence = EvidenceRun(args.output_root, args.mode, {**conditions, "route": route})
    options = {"directory": str(evidence.path), "mode": args.mode,
               "device_id": conditions["device_id"], "adapter": args.adapter}
    monitor = None
    old_log_dir = os.environ.get("EMG_LOG_DIR")
    os.environ["EMG_LOG_DIR"] = str(evidence.path / "process-logs")
    outcome = "error"
    print(f"{route} 报告目录: {evidence.path}", flush=True)
    try:
        if args.mode == "real":
            evidence.report["host_before"] = host_bluetooth_snapshot()
            monitor = HciMonitor(evidence.path, args.adapter, 100)  # includes 20s cleanup margin
            monitor.start()
            evidence.event("hci_monitor_ready", controller=args.adapter)
        if route == "L":
            probe = run_direct_probe(options)
            evidence.report["gatt_probe"] = probe
            outcome = probe["outcome"]
        else:
            from emg_client.acceptance.product import run_product

            run_product(evidence, mode=args.mode, device_id=conditions["device_id"],
                        sample_rate=2000, tick_unit="us", scan_adapter=args.adapter,
                        config_path=args.config, gatt_probe=options)
            outcome = evidence.report["gatt_probe"]["outcome"]
    except (KeyboardInterrupt, EOFError) as exc:
        outcome = "cancelled"
        evidence.error(exc)
    except Exception as exc:
        outcome = getattr(exc, "outcome", "error")
        evidence.error(exc)
    finally:
        if (evidence.path / "gatt-probe.json").exists():
            evidence.report["gatt_probe"] = json.loads(
                (evidence.path / "gatt-probe.json").read_text(encoding="utf-8"))
        if monitor is not None:
            monitor.stop()
            evidence.report["hci_monitor"] = monitor.result
            monitor_ok = (monitor.ready and monitor.result.get("stopped")
                          and monitor.result.get("exit_code") in (0, 130)
                          and not monitor.result.get("cleanup_error"))
            trace = extract_trace(monitor.trace, device_id=conditions["device_id"],
                                  adapter=args.adapter, probe=evidence.report.get("gatt_probe", {}))
            if not monitor_ok:
                trace["issues"].append("monitor_incomplete_or_timed_out")
                trace["classification"] = "incomparable"
            evidence.report["hci_analysis"] = trace
            write_json(evidence.path / "hci-analysis.json", trace)
            if outcome == "gatt_hold_completed":
                if trace["classification"] != "target_trace_recorded":
                    outcome = "incomparable"
                elif trace.get("hold_supervision_windows", 0) < 3:
                    outcome = "hold_window_insufficient"
                elif not trace.get("fresh_read_confirmed"):
                    outcome = "liveness_evidence_insufficient"
                else:
                    evidence.report["gatt_probe"]["att_evidence"] = "fresh_read_confirmed_by_hci"
            evidence.report["host_after"] = host_bluetooth_snapshot()
        if old_log_dir is None:
            os.environ.pop("EMG_LOG_DIR", None)
        else:
            os.environ["EMG_LOG_DIR"] = old_log_dir
        evidence.finish(outcome)
        print(f"{route} 结果: {outcome}", flush=True)
    return evidence


def can_continue(evidence):
    if evidence.report["outcome"] != "gatt_hold_completed":
        return False
    # A successful out-of-range connection already refutes the simple correlation.
    return evidence.report.get("hci_analysis", {}).get("interval_within_request", True)


def main(argv=None):
    parser = argparse.ArgumentParser(description="S015 bounded L→P GATT diagnostic; default Mock")
    parser.add_argument("--mode", choices=("mock", "real"), default="mock")
    parser.add_argument("--device-id")
    parser.add_argument("--adapter", default="hci0")
    parser.add_argument("--expected-usb-id",
                        help="Optional controller identity check, e.g. 10d7:b012")
    parser.add_argument("--config", type=Path)
    parser.add_argument("--direct-only", action="store_true",
                        help="One headless GATT hold/read probe; no product GUI or camera")
    parser.add_argument("--check", action="store_true", help="Read configuration/identity only")
    parser.add_argument("--output-root", type=Path,
                        default=Path(__file__).resolve().parents[3] / "logs" / "gatt-diagnostic")
    args = parser.parse_args(argv)
    if args.mode == "real" and not args.device_id:
        parser.error("Real diagnostics require an exact --device-id")
    args.device_id = args.device_id or "AA:BB:CC:DD:EE:01"
    try:
        conditions = preflight(args)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    if args.check:
        print(json.dumps(conditions, ensure_ascii=False, indent=2))
        print("检查通过；未扫描、未连接、未抓包。")
        return 0
    if args.mode == "mock":
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    routes = ("L",) if args.direct_only else ("L", "P")
    print("本轮只执行一次L链路诊断，不启动GUI或相机。" if args.direct_only else
          "最多 L→P 两次入口调用；失败或证据不足停止，不做应用重连或断电。", flush=True)
    results = []
    for route in routes:
        if route == "P" and args.mode == "real":
            try:
                response = input(
                    "L 已通过。保持同一位置/端口/供电/其他连接；按回车开始 P，输入其他内容结束。\n"
                )
            except (KeyboardInterrupt, EOFError):
                response = "cancel"
            if response:
                results[-1].event("batch_stopped_by_operator")
                return 130
            results[-1].event("operator_continued_same_conditions")
        try:
            current = preflight(args)
        except (OSError, ValueError) as exc:
            if results:
                results[-1].event("batch_preflight_failed", error=str(exc))
            print(f"运行前检查失败，停止本批：{exc}", flush=True)
            return 2
        if current != conditions:
            print("检查条件发生变化，停止对照。", flush=True)
            return 2
        evidence = run_one(route, args, current)
        results.append(evidence)
        evidence.report["comparison_runs"] = [str(run.path) for run in results]
        evidence.save()
        if not can_continue(evidence):
            evidence.event("batch_stopped",
                           reason="failure_insufficient_evidence_or_counterexample")
            print("本批停止，请回传报告目录；不重复旧入口。", flush=True)
            return 130 if evidence.report["outcome"] == "cancelled" else 2
    label = "L" if args.direct_only else "L/P"
    print(f"本次 {label} 短期诊断完成；真实产品三包与平台验收仍需后续证据。", flush=True)
    return 0
