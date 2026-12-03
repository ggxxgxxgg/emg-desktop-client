"""Big-endian FAD3 binary packet encoder/decoder and anomaly auditing aligned with Android."""

from __future__ import annotations

import struct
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
from emg_client.platform_adapters.clock import host_monotonic_ns

_SEGMENT_HEADER_STRUCT = struct.Struct(">QH")
_CHANNELS_16_STRUCT = struct.Struct(">16H")
_FULL_SEGMENT_16_STRUCT = struct.Struct(">QH16H")
_SEGMENT_AUDIT_STRUCT = struct.Struct(">qH32x")

_SEGMENT_DTYPE = np.dtype([("tick", ">i8"), ("channels", ">u2"), ("adc", ">u2", (16,))])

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
    """FAD3 wire segment; legacy tick_ms field holds raw ticks in the caller's configured unit."""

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
        tick_unit: str = "ms",
    ) -> None:
        if source_kind not in ("mock", "ble"):
            raise ValueError(f"Invalid source_kind {source_kind!r}")
        validate_sample_rate_hz(sample_rate_hz)
        if tick_unit not in ("ms", "us"):
            raise ValueError("tick_unit must be ms or us")
        self._tick_unit = tick_unit
        self._ticks_per_second = 1_000_000 if tick_unit == "us" else 1_000
        self._source_kind: EmgSourceKind = source_kind
        self._device_id: str = normalize_ble_device_id(device_id)
        self._sample_rate_hz: int = sample_rate_hz
        self._diagnostics: EmgStreamDiagnostics = (
            diagnostics
            if diagnostics is not None
            else EmgStreamDiagnostics(nominal_sample_rate_hz=sample_rate_hz)
        )
        self._diagnostics.nominal_sample_rate_hz = sample_rate_hz
        self._diagnostics.tick_unit = tick_unit
        self._drop_invalid_tick_segments = bool(drop_invalid_tick_segments)
        self._next_seq_num: int = 0
        self._clock_epoch_id = 0
        self._epoch_reason = "initial"
        self._epoch_last_tick: int | None = None
        self._epoch_open = False
        self._stream_offset_s = 0.0
        self._last_stream_s: float | None = None
        self._last_stream_host_ns: int | None = None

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
        self._clock_epoch_id = 0
        self._epoch_reason = "initial"
        self._epoch_last_tick = None
        self._epoch_open = False
        self._stream_offset_s = 0.0
        self._last_stream_s = None
        self._last_stream_host_ns = None

    def begin_clock_epoch(self, reason: str) -> None:
        """Start an explicit stream boundary without clearing sequence or cumulative counters."""
        if self._epoch_open:
            self._clock_epoch_id += 1
        self._epoch_open = False
        self._epoch_last_tick = None
        self._epoch_reason = reason

    def _stream_times(
        self, ticks: list[int] | np.ndarray, host_ns: int,
        device_times: np.ndarray | None = None,
    ) -> np.ndarray:
        if device_times is None:
            device_times = np.asarray(ticks, dtype=np.float64) / self._ticks_per_second
        if not self._epoch_open:
            self._stream_offset_s = 0.0
            if self._last_stream_s is not None and self._last_stream_host_ns is not None:
                gap_s = max(1.0 / self._sample_rate_hz,
                            (host_ns - self._last_stream_host_ns) / 1e9)
                self._stream_offset_s = self._last_stream_s + gap_s - device_times[0]
            self._diagnostics.clock_epochs.append({
                "epoch_id": self._clock_epoch_id, "reason": self._epoch_reason,
                "seq_start": self._next_seq_num, "first_tick_raw": int(ticks[0]),
                "tick_unit": self._tick_unit, "first_host_mono_ns": host_ns,
                "stream_offset_s": self._stream_offset_s,
                "mapping": "device_seconds_plus_offset; new epoch anchored to host gap",
            })
            self._diagnostics.clock_epoch_count += 1
            self._epoch_open = True
        stream_times = device_times + self._stream_offset_s
        self._last_stream_s = float(stream_times[-1])
        self._last_stream_host_ns = host_ns
        return stream_times

    def _parse_segments(
        self,
        packet: bytes | bytearray | memoryview,
        t_host_mono_ns: int | None = None,
    ) -> tuple[int, list[int], list[np.ndarray]]:
        host_ns = host_monotonic_ns() if t_host_mono_ns is None else int(t_host_mono_ns)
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
            tick = (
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

            if tick <= 0:
                diag.non_positive_tick_count += 1
                had_anomaly = True
                if self._drop_invalid_tick_segments:
                    continue
            elif self._epoch_last_tick is not None and tick < self._epoch_last_tick:
                diag.regression_tick_count += 1
                had_anomaly = True
                if self._drop_invalid_tick_segments:
                    continue
            elif self._epoch_last_tick is not None:
                delta_tick_ms = (tick - self._epoch_last_tick) * 1000.0 / self._ticks_per_second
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

            if tick > 0:
                if diag.first_tick_ms is None:
                    diag.first_tick_ms = tick * 1000.0 / self._ticks_per_second
                    diag.first_tick_raw = tick
                if self._epoch_last_tick is None or tick >= self._epoch_last_tick:
                    self._epoch_last_tick = tick
                    diag.last_tick_ms = tick * 1000.0 / self._ticks_per_second
                    diag.last_tick_raw = tick

            uv = (
                np.asarray(raw_channels, dtype=np.float64)
                - float(BleConstants.EMG_RAW_MIDPOINT)
            ) * BleConstants.EMG_UV_SCALE
            ticks.append(tick)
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
        stream_times = self._stream_times(ticks, host_ns)

        samples: list[EmgSample] = []
        for tick, uv, stream_s in zip(ticks, uv_rows, stream_times, strict=True):
            seq = self._next_seq_num
            self._next_seq_num += 1
            samples.append(
                EmgSample(
                    source_kind=self._source_kind,
                    device_id=self._device_id,
                    seq_num=seq,
                    t_host_mono_ns=host_ns,
                    t_device_s=tick / self._ticks_per_second,
                    tick_ms=tick * 1000.0 / self._ticks_per_second,
                    channels_uv=uv,
                    tick_raw=tick, tick_unit=self._tick_unit,
                    clock_epoch_id=self._clock_epoch_id, t_stream_s=float(stream_s),
                )
            )
        return samples

    def _fast_packet(self, packet: bytes | bytearray | memoryview, host: int) -> EmgBatch | None:
        """Audit a notification in one pass before committing any parser state.

        Small notifications do not benefit from multiple NumPy reductions. The
        signed header scan preserves the reference fallback for unusual ticks;
        ADC conversion still uses an owned float64 array, never the wire view.
        """
        try:
            view = memoryview(packet).cast("B")
        except TypeError:
            return None
        if (len(view) <= 1 or view[0] != BleConstants.PACKET_HEADER
                or (len(view) - 1) % _SEGMENT_DTYPE.itemsize):
            return None
        diag = self._diagnostics
        threshold = max(2.0, 2.5 * 1000.0 / max(1, diag.nominal_sample_rate_hz))
        threshold_ticks = threshold * self._ticks_per_second / 1000.0
        previous = self._epoch_last_tick
        duplicates = max_delta = 0
        payload = view[1:]
        for tick, channels in _SEGMENT_AUDIT_STRUCT.iter_unpack(payload):
            if tick <= 0 or channels != BleConstants.EMG_CHANNEL_COUNT:
                return None
            if previous is not None:
                delta = tick - previous
                if delta < 0 or delta > threshold_ticks:
                    return None
                duplicates += delta == 0
                if delta > max_delta:
                    max_delta = delta
            previous = tick

        wire = np.frombuffer(payload, dtype=_SEGMENT_DTYPE)
        ticks = wire["tick"].astype(np.int64)
        count = len(ticks)
        first_tick, last_tick = int(ticks[0]), int(ticks[-1])
        diag.duplicate_tick_count += duplicates
        diag.max_gap_ms = max(diag.max_gap_ms, max_delta * 1000.0 / self._ticks_per_second)
        if diag.first_tick_ms is None:
            diag.first_tick_ms = first_tick * 1000.0 / self._ticks_per_second
            diag.first_tick_raw = first_tick
        diag.last_tick_ms = last_tick * 1000.0 / self._ticks_per_second
        diag.last_tick_raw = self._epoch_last_tick = last_tick
        diag.total_packets += 1
        diag.valid_packets += 1
        diag.valid_samples += count
        if diag.first_host_mono_ns is None:
            diag.first_host_mono_ns = host
            diag.first_packet_samples = count
        elif diag.last_host_mono_ns is not None and host >= diag.last_host_mono_ns:
            diag.max_host_gap_ms = max(diag.max_host_gap_ms,
                                      (host - diag.last_host_mono_ns) / 1_000_000.0)
        diag.last_host_mono_ns = host
        diag.update_effective_hz()
        tick_float = ticks.astype(np.float64)
        device_times = tick_float / self._ticks_per_second
        stream_times = self._stream_times(ticks, host, device_times)
        seq_start = self._next_seq_num
        self._next_seq_num += count
        raw_uv = wire["adc"].astype(np.float64)
        raw_uv -= BleConstants.EMG_RAW_MIDPOINT
        raw_uv *= BleConstants.EMG_UV_SCALE
        return EmgBatch(
            source_kind=self._source_kind, device_id=self._device_id, seq_start=seq_start,
            t_host_mono_ns=np.full(count, host, dtype=np.int64), t_device_s=device_times,
            raw_uv=raw_uv, tick_ms=tick_float * 1000.0 / self._ticks_per_second,
            tick_raw=ticks, tick_unit=self._tick_unit, clock_epoch_id=self._clock_epoch_id,
            t_stream_s=stream_times, _trusted=True,
        )

    def _fast_batch(
        self, packets: Sequence[tuple[int, bytes | bytearray | memoryview]],
    ) -> EmgBatch | None:
        """Decode complete monotone notifications together; never mutate state on fallback."""
        payloads = []
        counts = []
        hosts = []
        for host, packet in packets:
            try:
                view = memoryview(packet).cast("B")
            except TypeError:
                return None
            if (len(view) <= 1 or view[0] != BleConstants.PACKET_HEADER
                    or (len(view) - 1) % _SEGMENT_DTYPE.itemsize):
                return None
            payloads.append(view[1:])
            counts.append((len(view) - 1) // _SEGMENT_DTYPE.itemsize)
            hosts.append(int(host))
        if not payloads:
            return None
        if len(hosts) > 1 and (any(b <= a for a, b in zip(hosts, hosts[1:], strict=False))
                               or (self._diagnostics.last_host_mono_ns is not None
                                   and hosts[0] <= self._diagnostics.last_host_mono_ns)):
            return None
        wire = np.frombuffer(payloads[0] if len(payloads) == 1 else b"".join(payloads),
                             dtype=_SEGMENT_DTYPE)
        ticks = wire["tick"].astype(np.int64)
        deltas = np.diff(ticks)
        first_tick, last_tick = int(ticks[0]), int(ticks[-1])
        if (np.any(ticks <= 0) or np.any(wire["channels"] != BleConstants.EMG_CHANNEL_COUNT)
                or np.any(deltas < 0)
                or (self._epoch_last_tick is not None and first_tick < self._epoch_last_tick)):
            return None
        # Unusual gaps use the reference path to preserve exact rounding. Repeated
        # millisecond ticks at 2000Hz are valid samples, with explicit duplicate counts.
        diag = self._diagnostics
        boundary_delta = (None if self._epoch_last_tick is None
                          else first_tick - self._epoch_last_tick)
        expected_step_ms = 1000.0 / max(1, diag.nominal_sample_rate_hz)
        threshold_ticks = max(2.0, 2.5 * expected_step_ms) * self._ticks_per_second / 1000.0
        if (np.any(deltas > threshold_ticks)
                or (boundary_delta is not None and boundary_delta > threshold_ticks)):
            return None
        max_delta = int(deltas.max()) if deltas.size else 0
        if boundary_delta is not None:
            max_delta = max(max_delta, boundary_delta)
        diag.duplicate_tick_count += int(np.count_nonzero(deltas == 0)) + int(boundary_delta == 0)
        diag.max_gap_ms = max(diag.max_gap_ms, max_delta * 1000.0 / self._ticks_per_second)
        if diag.first_tick_ms is None:
            diag.first_tick_ms = first_tick * 1000.0 / self._ticks_per_second
            diag.first_tick_raw = first_tick
        diag.last_tick_ms = last_tick * 1000.0 / self._ticks_per_second
        diag.last_tick_raw = last_tick
        self._epoch_last_tick = last_tick
        diag.total_packets += len(packets)
        diag.valid_packets += len(packets)
        diag.valid_samples += len(ticks)
        for host, count in zip(hosts, counts, strict=True):
            if diag.first_host_mono_ns is None:
                diag.first_host_mono_ns = host
                diag.first_packet_samples = count
            elif diag.last_host_mono_ns is not None and host >= diag.last_host_mono_ns:
                diag.max_host_gap_ms = max(diag.max_host_gap_ms,
                                          (host - diag.last_host_mono_ns) / 1_000_000.0)
            diag.last_host_mono_ns = host
        diag.update_effective_hz()
        stream_times = self._stream_times(ticks, hosts[0])
        self._last_stream_host_ns = hosts[-1]
        seq_start = self._next_seq_num
        self._next_seq_num += len(ticks)
        raw_uv = wire["adc"].astype(np.float64)
        raw_uv -= BleConstants.EMG_RAW_MIDPOINT
        raw_uv *= BleConstants.EMG_UV_SCALE
        return EmgBatch(
            source_kind=self._source_kind, device_id=self._device_id, seq_start=seq_start,
            t_host_mono_ns=(np.full(len(ticks), hosts[0], dtype=np.int64) if len(hosts) == 1
                            else np.repeat(np.asarray(hosts, dtype=np.int64), counts)),
            t_device_s=ticks.astype(np.float64) / self._ticks_per_second, raw_uv=raw_uv,
            tick_ms=ticks.astype(np.float64) * 1000.0 / self._ticks_per_second,
            tick_raw=ticks, tick_unit=self._tick_unit, clock_epoch_id=self._clock_epoch_id,
            t_stream_s=stream_times, _trusted=True,
        )

    def parse_packet_to_batch(
        self,
        packet: bytes | bytearray | memoryview,
        t_host_mono_ns: int | None = None,
    ) -> EmgBatch | None:
        """Parse a notification; malformed or discontinuous data retains reference auditing."""
        host_ns = host_monotonic_ns() if t_host_mono_ns is None else int(t_host_mono_ns)
        fast = self._fast_packet(packet, host_ns)
        if fast is not None:
            return fast
        host_ns, ticks, uv_rows = self._parse_segments(packet, t_host_mono_ns=host_ns)
        n_valid = len(ticks)
        if n_valid == 0:
            return None
        stream_times = self._stream_times(ticks, host_ns)
        seq_start = self._next_seq_num
        self._next_seq_num += n_valid
        tick_arr = np.asarray(ticks, dtype=np.int64)
        return EmgBatch(
            source_kind=self._source_kind, device_id=self._device_id, seq_start=seq_start,
            t_host_mono_ns=np.full((n_valid,), host_ns, dtype=np.int64),
            t_device_s=tick_arr.astype(np.float64) / self._ticks_per_second,
            raw_uv=np.vstack(uv_rows).astype(np.float64, copy=False),
            tick_ms=tick_arr.astype(np.float64) * 1000.0 / self._ticks_per_second,
            tick_raw=tick_arr, tick_unit=self._tick_unit, clock_epoch_id=self._clock_epoch_id,
            t_stream_s=stream_times, _trusted=True,
        )

    def parse_packets_to_batch(self, packets: Sequence[tuple[int, bytes]]) -> EmgBatch | None:
        """Decode a drained notification group with one set of owned output arrays."""
        if len(packets) == 1:
            host, packet = packets[0]
            return self.parse_packet_to_batch(packet, host)
        fast = self._fast_batch(packets)
        if fast is not None:
            return fast
        batches = [batch for host, packet in packets
                   if (batch := self.parse_packet_to_batch(packet, host)) is not None]
        if not batches:
            return None
        if len(batches) == 1:
            return batches[0]
        first = batches[0]
        arrays = {name: np.concatenate([getattr(batch, name) for batch in batches])
                  for name in ("t_host_mono_ns", "t_device_s", "raw_uv", "tick_ms",
                               "tick_raw", "t_stream_s")}
        return EmgBatch(source_kind=first.source_kind, device_id=first.device_id,
                        seq_start=first.seq_start, tick_unit=first.tick_unit,
                        clock_epoch_id=first.clock_epoch_id, **arrays, _trusted=True)
