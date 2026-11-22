"""Big-endian FAD3 binary packet encoder/decoder and anomaly auditing aligned with Android."""

from __future__ import annotations

import struct
import time
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from emg_client.emg.contracts import (
    BleConstants,
    EmgBatch,
    EmgSample,
    EmgSourceKind,
    EmgStreamDiagnostics,
    validate_sample_rate_hz,
)
from emg_client.platform_adapters.base import normalize_ble_device_id

_SEGMENT_HEADER_STRUCT = struct.Struct(">QH")
_CHANNELS_16_STRUCT = struct.Struct(">16H")
_FULL_SEGMENT_16_STRUCT = struct.Struct(">QH16H")

_UINT64_MASK = 0xFFFFFFFFFFFFFFFF
_UINT64_SIGN_BIT = 1 << 63
_UINT64_SIGN_WRAP = 1 << 64


def raw_uint16_to_uv(raw: np.ndarray | Sequence[int]) -> np.ndarray:
    """Convert raw uint16 ADC codes (0..65535) to microvolts: (raw - 32768) * 0.195."""
    arr = np.asarray(raw, dtype=np.float64)
    return (arr - float(BleConstants.EMG_RAW_MIDPOINT)) * BleConstants.EMG_UV_SCALE


def uv_to_raw_uint16(uv: np.ndarray | Sequence[float]) -> np.ndarray:
    """Quantize microvolt values back to raw uint16 ADC codes clipped to [0, 65535]."""
    arr = np.asarray(uv, dtype=np.float64)
    codes = np.rint(arr / BleConstants.EMG_UV_SCALE + float(BleConstants.EMG_RAW_MIDPOINT))
    return np.clip(codes, 0, 65535).astype(np.uint16)


@dataclass(frozen=True, slots=True)
class Fad3Segment:
    """Single FAD3 segment (tick_ms, channel_count, raw uint16 channel codes)."""

    tick_ms: int
    raw_channels: tuple[int, ...]
    channel_count: int = BleConstants.EMG_CHANNEL_COUNT

    def __init__(
        self,
        tick_ms: int,
        raw_channels: Sequence[int] | np.ndarray,
        channel_count: int | None = None,
    ) -> None:
        raw_tuple = tuple(int(v) & 0xFFFF for v in raw_channels)
        resolved_count = len(raw_tuple) if channel_count is None else int(channel_count)
        object.__setattr__(self, "tick_ms", int(tick_ms))
        object.__setattr__(self, "raw_channels", raw_tuple)
        object.__setattr__(self, "channel_count", resolved_count)

    @classmethod
    def from_uv(
        cls,
        tick_ms: int,
        uv_channels: Sequence[float] | np.ndarray,
        *,
        channel_count: int | None = None,
    ) -> Fad3Segment:
        raw_arr = uv_to_raw_uint16(uv_channels)
        return cls(
            tick_ms=tick_ms,
            raw_channels=raw_arr.tolist(),
            channel_count=channel_count,
        )


SegmentInput = (
    Fad3Segment
    | tuple[int, Sequence[int | float] | np.ndarray]
    | tuple[int, int, Sequence[int | float] | np.ndarray]
)


def _coerce_raw_channels(channels: Sequence[int | float] | np.ndarray) -> tuple[int, ...]:
    arr = np.asarray(channels)
    if np.issubdtype(arr.dtype, np.floating):
        raw_arr = uv_to_raw_uint16(arr)
        return tuple(int(v) for v in raw_arr.tolist())
    return tuple(int(v) & 0xFFFF for v in arr.tolist())


def encode_fad3_packet(
    segments: Sequence[SegmentInput],
    *,
    header: int = BleConstants.PACKET_HEADER,
    truncate_bytes: int = 0,
) -> bytes:
    """Encode 1..N segments into a big-endian FAD3 binary frame (0x02 + N * [>Q H 16H])."""
    buf = bytearray()
    buf.append(int(header) & 0xFF)

    for seg in segments:
        if isinstance(seg, Fad3Segment):
            tick_ms = seg.tick_ms
            channel_count = seg.channel_count
            raw_tuple = seg.raw_channels
        elif len(seg) == 2:
            tick_ms, channels = seg
            raw_tuple = _coerce_raw_channels(channels)
            channel_count = len(raw_tuple)
        elif len(seg) == 3:
            tick_ms, channel_count, channels = seg
            raw_tuple = _coerce_raw_channels(channels)
        else:
            raise ValueError(f"Unsupported segment descriptor: {seg!r}")

        tick_u64 = int(tick_ms) & _UINT64_MASK
        ch_u16 = int(channel_count) & 0xFFFF

        if (
            ch_u16 == BleConstants.EMG_CHANNEL_COUNT
            and len(raw_tuple) == BleConstants.EMG_CHANNEL_COUNT
        ):
            buf.extend(_FULL_SEGMENT_16_STRUCT.pack(tick_u64, ch_u16, *raw_tuple))
        else:
            buf.extend(_SEGMENT_HEADER_STRUCT.pack(tick_u64, ch_u16))
            if raw_tuple:
                buf.extend(struct.pack(f">{len(raw_tuple)}H", *raw_tuple))

    if truncate_bytes > 0:
        keep = max(0, len(buf) - int(truncate_bytes))
        return bytes(buf[:keep])
    return bytes(buf)


class EmgPacketParser:
    """Big-endian FAD3 packet parser with anomaly counters aligned with EmgPacketParser.kt."""

    def __init__(
        self,
        *,
        source_kind: EmgSourceKind = "ble",
        device_id: str = "00:00:00:00:00:00",
        sample_rate_hz: int = BleConstants.DEFAULT_SAMPLE_RATE_HZ,
        diagnostics: EmgStreamDiagnostics | None = None,
        drop_invalid_tick_segments: bool = True,
    ) -> None:
        if source_kind not in ("mock", "ble"):
            raise ValueError(f"Invalid source_kind {source_kind!r}")
        validate_sample_rate_hz(sample_rate_hz)
        self._source_kind: EmgSourceKind = source_kind
        self._device_id: str = normalize_ble_device_id(device_id)
        self._sample_rate_hz: int = sample_rate_hz
        self._diagnostics: EmgStreamDiagnostics = (
            diagnostics
            if diagnostics is not None
            else EmgStreamDiagnostics(nominal_sample_rate_hz=sample_rate_hz)
        )
        self._diagnostics.nominal_sample_rate_hz = sample_rate_hz
        self._drop_invalid_tick_segments = bool(drop_invalid_tick_segments)
        self._next_seq_num: int = 0

    @property
    def source_kind(self) -> EmgSourceKind:
        return self._source_kind

    @property
    def device_id(self) -> str:
        return self._device_id

    @property
    def sample_rate_hz(self) -> int:
        return self._sample_rate_hz

    @property
    def diagnostics(self) -> EmgStreamDiagnostics:
        return self._diagnostics

    @property
    def next_seq_num(self) -> int:
        return self._next_seq_num

    def reset(self) -> None:
        """Reset parser sequence counter and stream diagnostics."""
        self._diagnostics.reset()
        self._next_seq_num = 0

    def _parse_segments(
        self,
        packet: bytes | bytearray | memoryview,
        t_host_mono_ns: int | None = None,
    ) -> tuple[int, list[int], list[np.ndarray]]:
        host_ns = time.monotonic_ns() if t_host_mono_ns is None else int(t_host_mono_ns)
        diag = self._diagnostics
        diag.total_packets += 1

        try:
            view = memoryview(packet).cast("B")
        except TypeError:
            diag.invalid_header_count += 1
            diag.malformed_packets += 1
            return host_ns, [], []

        total_len = len(view)
        if total_len == 0:
            diag.empty_packets += 1
            diag.invalid_header_count += 1
            diag.malformed_packets += 1
            return host_ns, [], []

        if view[0] != BleConstants.PACKET_HEADER:
            diag.invalid_header_count += 1
            diag.malformed_packets += 1
            return host_ns, [], []

        if total_len == 1:
            diag.truncated_segment_count += 1
            diag.malformed_packets += 1
            return host_ns, [], []

        ticks: list[int] = []
        uv_rows: list[np.ndarray] = []
        had_anomaly = False
        offset = 1

        while offset < total_len:
            if offset + BleConstants.FAD3_SEGMENT_HEADER_BYTES > total_len:
                diag.truncated_segment_count += 1
                had_anomaly = True
                break

            tick_raw, channel_count = _SEGMENT_HEADER_STRUCT.unpack_from(view, offset)
            tick_ms = (
                tick_raw - _UINT64_SIGN_WRAP
                if tick_raw >= _UINT64_SIGN_BIT
                else tick_raw
            )

            if (
                channel_count <= 0
                or channel_count > BleConstants.MAX_SEGMENT_CHANNELS
                or channel_count != BleConstants.EMG_CHANNEL_COUNT
            ):
                diag.channel_mismatch_count += 1
                had_anomaly = True
                break

            if offset + BleConstants.FAD3_SEGMENT_BYTES > total_len:
                diag.truncated_segment_count += 1
                had_anomaly = True
                break

            raw_channels = _CHANNELS_16_STRUCT.unpack_from(
                view,
                offset + BleConstants.FAD3_SEGMENT_HEADER_BYTES,
            )
            offset += BleConstants.FAD3_SEGMENT_BYTES

            if tick_ms <= 0:
                diag.non_positive_tick_count += 1
                had_anomaly = True
                if self._drop_invalid_tick_segments:
                    continue
            elif diag.last_tick_ms is not None and tick_ms < diag.last_tick_ms:
                diag.regression_tick_count += 1
                had_anomaly = True
                if self._drop_invalid_tick_segments:
                    continue
            elif diag.last_tick_ms is not None:
                delta_tick_ms = float(tick_ms - diag.last_tick_ms)
                if delta_tick_ms == 0.0:
                    diag.duplicate_tick_count += 1
                if delta_tick_ms > diag.max_gap_ms:
                    diag.max_gap_ms = delta_tick_ms

                expected_step_ms = 1000.0 / max(1, diag.nominal_sample_rate_hz)
                jump_threshold_ms = max(2.0, 2.5 * expected_step_ms)
                if delta_tick_ms > jump_threshold_ms:
                    diag.tick_jump_count += 1
                    missing = max(0, int(round(delta_tick_ms / expected_step_ms)) - 1)
                    diag.estimated_missing_samples += missing

            if tick_ms > 0:
                if diag.first_tick_ms is None:
                    diag.first_tick_ms = tick_ms
                if diag.last_tick_ms is None or tick_ms >= diag.last_tick_ms:
                    diag.last_tick_ms = tick_ms

            uv = (
                np.asarray(raw_channels, dtype=np.float64)
                - float(BleConstants.EMG_RAW_MIDPOINT)
            ) * BleConstants.EMG_UV_SCALE
            ticks.append(tick_ms)
            uv_rows.append(uv)
            diag.valid_samples += 1

        if had_anomaly:
            diag.malformed_packets += 1

        n_valid = len(ticks)
        if n_valid > 0:
            diag.valid_packets += 1
            if diag.first_host_mono_ns is None:
                diag.first_host_mono_ns = host_ns
                diag.first_packet_samples = n_valid
            elif diag.last_host_mono_ns is not None and host_ns >= diag.last_host_mono_ns:
                host_gap_ms = (host_ns - diag.last_host_mono_ns) / 1_000_000.0
                if host_gap_ms > diag.max_host_gap_ms:
                    diag.max_host_gap_ms = host_gap_ms
            diag.last_host_mono_ns = host_ns
            diag.update_effective_hz()

        return host_ns, ticks, uv_rows

    def parse_packet(
        self,
        packet: bytes | bytearray | memoryview,
        t_host_mono_ns: int | None = None,
    ) -> list[EmgSample]:
        """Parse a FAD3 binary frame into EmgSample items (never raises on malformed data)."""
        host_ns, ticks, uv_rows = self._parse_segments(packet, t_host_mono_ns=t_host_mono_ns)
        if not ticks:
            return []

        samples: list[EmgSample] = []
        for tick_ms, uv in zip(ticks, uv_rows, strict=True):
            seq = self._next_seq_num
            self._next_seq_num += 1
            samples.append(
                EmgSample(
                    source_kind=self._source_kind,
                    device_id=self._device_id,
                    seq_num=seq,
                    t_host_mono_ns=host_ns,
                    t_device_s=float(tick_ms) / 1000.0,
                    tick_ms=tick_ms,
                    channels_uv=uv,
                )
            )
        return samples

    def parse_packet_to_batch(
        self,
        packet: bytes | bytearray | memoryview,
        t_host_mono_ns: int | None = None,
    ) -> EmgBatch | None:
        """Parse a FAD3 binary frame into a vectorized EmgBatch (or None if 0 valid samples)."""
        host_ns, ticks, uv_rows = self._parse_segments(packet, t_host_mono_ns=t_host_mono_ns)
        n_valid = len(ticks)
        if n_valid == 0:
            return None

        seq_start = self._next_seq_num
        self._next_seq_num += n_valid

        tick_arr = np.asarray(ticks, dtype=np.int64)
        return EmgBatch(
            source_kind=self._source_kind,
            device_id=self._device_id,
            seq_start=seq_start,
            t_host_mono_ns=np.full((n_valid,), host_ns, dtype=np.int64),
            t_device_s=tick_arr.astype(np.float64) / 1000.0,
            raw_uv=np.vstack(uv_rows).astype(np.float64, copy=False),
            tick_ms=tick_arr,
        )
