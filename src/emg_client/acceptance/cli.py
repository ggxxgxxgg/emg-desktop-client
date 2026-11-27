"""CLI for Mock rehearsals, operator-run real BLE acceptance, and evidence-only reviews."""

from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

from emg_client.acceptance.ble import LinkAcceptance, LinkOptions
from emg_client.acceptance.evidence import EvidenceRun, review_run, write_json


def positive_seconds(value: str) -> float:
    number = float(value)
    if not math.isfinite(number) or number <= 0 or number > 300:
        raise argparse.ArgumentTypeError("duration must be finite and in (0, 300] seconds")
    return number


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "S018 BLE acceptance. Default: Mock only. --mode real is for manual local execution."
        )
    )
    parser.add_argument("--mode", choices=("mock", "real"), default="mock")
    parser.add_argument(
        "--suite",
        choices=("all", "link", "product", "scan"),
        default="all",
        help="scan: unfiltered discovery evidence only; never connects or collects",
    )
    parser.add_argument(
        "--device-id", help="Exact MAC/CoreBluetooth UUID; connect on first detection"
    )
    parser.add_argument("--device-name", default="wristband2")
    parser.add_argument("--sample-rate", type=int, choices=(1000, 2000), default=2000)
    parser.add_argument("--scan-seconds", type=positive_seconds, default=30)
    parser.add_argument("--duration-seconds", type=positive_seconds, default=300)
    parser.add_argument("--restart-seconds", type=positive_seconds, default=10)
    parser.add_argument("--stop-seconds", type=positive_seconds, default=5)
    parser.add_argument("--recovery-seconds", type=positive_seconds, default=90)
    parser.add_argument(
        "--skip-disconnect",
        action="store_true",
        help="Targeted rerun only; recovery remains explicitly untested",
    )
    parser.add_argument(
        "--product-seconds",
        type=positive_seconds,
        help="Continuous product session: default 15 real / 0.5 Mock seconds",
    )
    parser.add_argument(
        "--config", type=Path, help="Product camera/model/platform JSON configuration"
    )
    parser.add_argument(
        "--close-after-product",
        action="store_true",
        help="Close GUI after capture; default real mode keeps it open for upload",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=(Path(__file__).resolve().parents[3] / "logs" / "ble-acceptance"),
        help="Parent of a new unique report directory (printed before scanning)",
    )
    parser.add_argument(
        "--review-run",
        type=Path,
        help="Review an existing run's ZIPs/upload ledger only; never scans BLE",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.review_run:
        path = args.review_run.expanduser().resolve()
        if not (path / "report.json").is_file():
            parser.error("--review-run must contain report.json")
        result = review_run(path)
        output = path / ("review-" + datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ") + ".json")
        write_json(output, result)
        print(f"Review saved: {output}")
        return 0
    if args.mode == "real" and args.suite == "product" and not args.device_id:
        parser.error("real product suite requires --device-id (from the link report)")
    options = LinkOptions(
        **{name: getattr(args, name) for name in LinkOptions.__dataclass_fields__}
    )
    effective = {
        key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()
    }
    effective["link"] = asdict(options)
    evidence = EvidenceRun(args.output_root, args.mode, effective)
    print(f"报告目录: {evidence.path}", flush=True)
    print(
        "模拟运行（不代表真机验收）" if args.mode == "mock" else "用户手动真实设备测试", flush=True
    )
    if args.mode == "mock":
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    old_log_dir = os.environ.get("EMG_LOG_DIR")
    os.environ["EMG_LOG_DIR"] = str(evidence.path / "process-logs")
    outcome, exit_code = "completed", 0
    try:
        device_id = args.device_id
        if args.suite == "scan":
            LinkAcceptance(options, evidence).run(scan_only=True)
            outcome = "scan_completed"
        elif args.suite in ("all", "link"):
            device_id = LinkAcceptance(options, evidence).run()
        if args.suite in ("all", "product"):
            from emg_client.acceptance.product import run_product

            run_product(
                evidence,
                mode=args.mode,
                device_id=device_id,
                sample_rate=args.sample_rate,
                config_path=args.config,
                continuous_seconds=args.product_seconds or (0.5 if args.mode == "mock" else 15),
                keep_open=args.mode == "real" and not args.close_after_product,
            )
    except (KeyboardInterrupt, EOFError) as exc:
        outcome, exit_code = "cancelled", 130
        evidence.error(exc)
    except Exception as exc:
        outcome, exit_code = getattr(exc, "outcome", "error"), 2
        evidence.error(exc)
    finally:
        if old_log_dir is None:
            os.environ.pop("EMG_LOG_DIR", None)
        else:
            os.environ["EMG_LOG_DIR"] = old_log_dir
        evidence.finish(outcome)
        print(f"结果: {outcome}；报告: {evidence.path / 'report.json'}", flush=True)
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
