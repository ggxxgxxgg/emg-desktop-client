"""EMG domain package (FAD3 parser, device sources, and real-time preprocessing pipeline)."""

from __future__ import annotations

from emg_client.emg.contracts import (
    VALID_SOURCE_KINDS,
    BleConstants,
    BleDeviceConfig,
    BleGattCommandBuilder,
    EmgBatch,
    EmgQualityMetrics,
    EmgSample,
    EmgSourceKind,
    EmgStreamDiagnostics,
    validate_sample_rate_hz,
)
from emg_client.emg.mock_source import (
    DEFAULT_MOCK_DEVICE_ID,
    MockEmgSource,
    MockWaveformConfig,
)
from emg_client.emg.parser import (
    EmgPacketParser,
    Fad3Segment,
    encode_fad3_packet,
    raw_uint16_to_uv,
    uv_to_raw_uint16,
)
from emg_client.emg.source import EmgDeviceSource

EMG_CHANNEL_COUNT = BleConstants.EMG_CHANNEL_COUNT
EMG_RAW_MIDPOINT = BleConstants.EMG_RAW_MIDPOINT
EMG_UV_SCALE = BleConstants.EMG_UV_SCALE

__all__ = [
    "DEFAULT_MOCK_DEVICE_ID",
    "EMG_CHANNEL_COUNT",
    "EMG_RAW_MIDPOINT",
    "EMG_UV_SCALE",
    "VALID_SOURCE_KINDS",
    "BleConstants",
    "BleDeviceConfig",
    "BleGattCommandBuilder",
    "EmgBatch",
    "EmgDeviceSource",
    "EmgPacketParser",
    "EmgQualityMetrics",
    "EmgSample",
    "EmgSourceKind",
    "EmgStreamDiagnostics",
    "Fad3Segment",
    "MockEmgSource",
    "MockWaveformConfig",
    "encode_fad3_packet",
    "raw_uint16_to_uv",
    "uv_to_raw_uint16",
    "validate_sample_rate_hz",
]
