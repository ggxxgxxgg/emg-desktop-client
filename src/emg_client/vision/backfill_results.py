"""Versioned, bounded-memory binary landmark handoff. No pickle or image payloads."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

from emg_client.vision.contracts import HandLandmarkFrame
from emg_client.vision.quality import CaptureQuality

RESULT_DTYPE = np.dtype(
    [
        ("ordinal", "<i8"),
        ("seq", "<i8"),
        ("host", "<i8"),
        ("timestamp", "<f8"),
        ("detected", "?"),
        ("world_valid", "?"),
        ("norm_valid", "?"),
        ("world", "<f8", (21, 3)),
        ("norm", "<f8", (21, 2)),
        ("hand", "S16"),
        ("score", "<f8"),
        ("latency_ms", "<f8"),
        ("capture_fps", "<f8"),
        ("augmented", "?"),
    ]
)
SCHEMA = "emg_offline_landmarks_v1"


def file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write_result_header(stream: BinaryIO, count: int) -> None:
    np.lib.format.write_array_header_1_0(
        stream,
        {
            "descr": np.lib.format.dtype_to_descr(RESULT_DTYPE),
            "fortran_order": False,
            "shape": (count,),
        },
    )


def encode_result(frame: HandLandmarkFrame, ordinal: int, capture_fps: float) -> bytes:
    row = np.zeros(1, dtype=RESULT_DTYPE)
    row["ordinal"], row["seq"], row["host"] = ordinal, frame.seq_num, frame.t_host_mono_ns
    row["timestamp"], row["detected"] = frame.timestamp_s, frame.hand_detected
    for field, value, shape in (
        ("world", frame.world_landmarks_m, (21, 3)),
        ("norm", frame.norm_landmarks_xy, (21, 2)),
    ):
        if value is not None:
            if value.shape != shape or not np.isfinite(value).all():
                raise ValueError(f"Invalid {field} landmark array at {ordinal}")
            row[field], row[field + "_valid"] = value, True
    if frame.hand_detected and not (row["world_valid"][0] and row["norm_valid"][0]):
        raise ValueError(f"Detected hand missing coordinates at {ordinal}")
    hand = (frame.handedness or "").encode("ascii")
    if len(hand) > 16:
        raise ValueError("Handedness label exceeds binary schema")
    row["hand"] = hand
    row["score"] = frame.handedness_score if frame.handedness_score is not None else math.nan
    row["latency_ms"], row["capture_fps"] = frame.inference_latency_ms, capture_fps
    row["augmented"] = frame.augmented
    return row.tobytes()


def iter_result_rows(path: Path, count: int) -> Iterator[np.void]:
    """Validate exact shape/dtype/byte length before exposing bounded batches."""
    with path.open("rb") as stream:
        if np.lib.format.read_magic(stream) != (1, 0):
            raise ValueError("Unsupported backfill array version")
        shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream)
        if shape != (count,) or fortran or dtype != RESULT_DTYPE:
            raise ValueError("Backfill array schema/count mismatch")
        if path.stat().st_size != stream.tell() + count * RESULT_DTYPE.itemsize:
            raise ValueError("Truncated or oversized backfill array")
        remaining = count
        while remaining:
            n = min(remaining, 512)
            block = stream.read(n * RESULT_DTYPE.itemsize)
            if len(block) != n * RESULT_DTYPE.itemsize:
                raise ValueError("Backfill array changed during read")
            yield from np.frombuffer(block, dtype=RESULT_DTYPE)
            remaining -= n


def read_result_manifest(
    result_dir: str | Path,
    *,
    session_id: str,
    camera_id: str,
) -> dict[str, Any]:
    directory = Path(result_dir)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest.get("schema") != SCHEMA
        or manifest.get("completed") is not True
        or manifest.get("session_id") != session_id
        or manifest.get("camera_id") != camera_id
        or type(manifest.get("frame_count")) is not int
        or manifest["frame_count"] < 0
        or manifest.get("decoded_frames") != manifest["frame_count"]
        or manifest.get("inferred_frames") != manifest["frame_count"]
        or manifest.get("frames_sha256") != file_sha256(directory / "frames.npy")
    ):
        raise ValueError("Incomplete, corrupt or wrong-session backfill result")
    return manifest


def iter_backfill_results(
    result_dir: str | Path,
    *,
    session_id: str,
    camera_id: str,
) -> Iterator[HandLandmarkFrame]:
    """Consumer validates identity, digest, ordering and values; arrays own their data."""
    manifest = read_result_manifest(result_dir, session_id=session_id, camera_id=camera_id)
    previous_seq = previous_host = -1
    previous_time = -math.inf
    for ordinal, row in enumerate(
        iter_result_rows(
            Path(result_dir) / "frames.npy",
            manifest["frame_count"],
        )
    ):
        if (
            row["ordinal"] != ordinal
            or row["seq"] <= previous_seq
            or row["host"] <= previous_host
            or not math.isfinite(float(row["timestamp"]))
            or row["timestamp"] < previous_time
            or not math.isfinite(float(row["latency_ms"]))
            or row["latency_ms"] < 0
            or not math.isfinite(float(row["capture_fps"]))
            or row["capture_fps"] < 0
        ):
            raise ValueError(f"Invalid backfill ordering/metadata at {ordinal}")
        previous_seq, previous_host, previous_time = row["seq"], row["host"], row["timestamp"]
        world = row["world"].copy() if row["world_valid"] else None
        norm = row["norm"].copy() if row["norm_valid"] else None
        if (
            (world is not None and not np.isfinite(world).all())
            or (norm is not None and not np.isfinite(norm).all())
            or (row["detected"] and (world is None or norm is None))
        ):
            raise ValueError(f"Invalid backfill coordinates at {ordinal}")
        hand = bytes(row["hand"]).decode("ascii") or None
        score = None if math.isnan(float(row["score"])) else float(row["score"])
        if score is not None and (not math.isfinite(score) or not 0 <= score <= 1):
            raise ValueError(f"Invalid handedness confidence at {ordinal}")
        yield HandLandmarkFrame(
            camera_id=camera_id,
            seq_num=int(row["seq"]),
            t_host_mono_ns=int(row["host"]),
            timestamp_s=float(row["timestamp"]),
            hand_detected=bool(row["detected"]),
            world_landmarks_m=world,
            norm_landmarks_xy=norm,
            handedness=hand,
            handedness_score=score,
            inference_latency_ms=float(row["latency_ms"]),
            augmented=bool(row["augmented"]),
            quality=CaptureQuality.evaluate(hand, score, norm, float(row["capture_fps"])),
        )
