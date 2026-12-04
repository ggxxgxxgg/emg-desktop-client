"""Writable locations and standard streams for a bundled desktop application."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def prepare_packaged_runtime() -> None:
    from PySide6.QtCore import QCoreApplication, QStandardPaths

    QCoreApplication.setApplicationName("emg-desktop-client")
    location = Path(QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation))
    logs = Path(os.environ.get("EMG_LOG_DIR", str(location / "logs"))).expanduser()
    logs.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("EMG_LOG_DIR", str(logs))
    for name in ("stdout", "stderr"):
        if getattr(sys, name) is None:
            setattr(sys, name, (logs / "launcher.log").open("a", encoding="utf-8", buffering=1))
    if sys.stdin is None:
        sys.stdin = open(os.devnull, encoding="utf-8")


def packaged_data_root(configured: str, config_path: Path | None) -> str:
    """Resolve relative saved data beside its config or in the user's app data."""
    path = Path(configured).expanduser()
    if path.is_absolute():
        return str(path)
    if config_path is not None:
        return str(config_path.resolve().parent / path)
    from PySide6.QtCore import QStandardPaths

    base = Path(QStandardPaths.writableLocation(QStandardPaths.AppLocalDataLocation))
    return str(base / path)


def check_packaged_model() -> dict[str, object]:
    """Exercise the native inference libraries using the verified bundled model."""
    import numpy as np

    from emg_client.vision.contracts import VisionFramePacket
    from emg_client.vision.mediapipe_runner import MediaPipeTasksBackend

    backend = MediaPipeTasksBackend(
        verify_model_sha256=True, accelerator_preference="cpu",
    )
    try:
        frame = VisionFramePacket(
            camera_id="package-check", seq_num=1, t_host_mono_ns=1_000_000,
            timestamp_s=0.001, pixels=np.zeros((64, 64, 3), dtype=np.uint8),
            width=64, height=64,
        )
        result = backend.detect(frame, 1)
        return {"delegate": backend.active_delegate, "hand_detected": result.hand_detected,
                "model_bytes": backend.model_size_bytes}
    finally:
        backend.close()
