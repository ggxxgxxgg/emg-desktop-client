"""Unified cross-process structured logging setup."""

from __future__ import annotations

import json
import logging
import os
import sys
import time
from pathlib import Path


class StructuredLogFormatter(logging.Formatter):
    """Formats log records as compact JSON or readable structured lines with process role."""

    def __init__(self, process_role: str = "P1-GUI", json_mode: bool = False) -> None:
        super().__init__()
        self.process_role = process_role
        self.json_mode = json_mode

    def format(self, record: logging.LogRecord) -> str:
        role = getattr(record, "process_role", self.process_role)
        ts_iso = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(record.created))
        ms = int((record.created - int(record.created)) * 1000)
        timestamp = f"{ts_iso}.{ms:03d}"

        if self.json_mode:
            payload = {
                "timestamp": timestamp,
                "level": record.levelname,
                "role": role,
                "pid": record.process,
                "logger": record.name,
                "message": record.getMessage(),
            }
            if record.exc_info:
                payload["exception"] = self.formatException(record.exc_info)
            return json.dumps(payload, ensure_ascii=False)

        base = (
            f"{timestamp} [{record.levelname:<7}] "
            f"[{role}|pid={record.process}] {record.name}: {record.getMessage()}"
        )
        if record.exc_info:
            return f"{base}\n{self.formatException(record.exc_info)}"
        return base


def configure_process_logging(
    process_role: str = "P1-GUI",
    level: int | str = logging.INFO,
    log_dir: Path | None = None,
    json_mode: bool = False,
) -> logging.Logger:
    """Configure root and package logger for a spawned worker or main GUI process."""
    root = logging.getLogger("emg_client")
    root.setLevel(level)
    root.propagate = False
    if log_dir is None and os.environ.get("EMG_LOG_DIR"):
        log_dir = Path(os.environ["EMG_LOG_DIR"])

    # Clear existing handlers to make configuration idempotent per process
    for handler in list(root.handlers):
        root.removeHandler(handler)
        handler.close()

    formatter = StructuredLogFormatter(process_role=process_role, json_mode=json_mode)

    if sys.stderr is not None:
        stream_handler = logging.StreamHandler(sys.stderr)
        stream_handler.setFormatter(formatter)
        root.addHandler(stream_handler)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        safe_role = process_role.lower().replace("/", "_").replace(" ", "_")
        file_path = log_dir / f"{safe_role}-{os.getpid()}.log"
        file_handler = logging.FileHandler(file_path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        root.addHandler(file_handler)

    return root
