"""EMG domain package (FAD3 parser, device sources, and real-time preprocessing pipeline)."""

from __future__ import annotations

from emg_client.emg.ble_source import (
    BleakEmgSource,
    BleakGattTransport,
    BleConnectionPhase,
    BleDiscoveredDevice,
    BleGattTransport,
    BleLinkDiagnostics,
    SimulatedBleGattTransport,
    calculate_reconnect_backoff_ms,
    filter_and_rank_discovered_devices,
)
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
from emg_client.emg.filter_config import (
    VALID_NORMALIZE_MODES,
    VALID_NOTCH_STRATEGIES,
    VALID_NOTCH_WIDTH_MODES,
    VALID_RECTIFY_MODES,
    VALID_UPDATE_STRATEGIES,
    EmgPipelineConfig,
    FilterEpochEvent,
    NormalizeMode,
    NotchStrategy,
    NotchWidthMode,
    RectifyMode,
    UpdateStrategy,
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
from emg_client.emg.pipeline import EmgPipeline
from emg_client.emg.source import EmgDeviceSource
from emg_client.emg.stages import (
    BandpassStage,
    EmgStage,
    NormalizeStage,
    NotchStage,
    RectifyStage,
    SosFilterStage,
    fuse_sos_stages,
)

EMG_CHANNEL_COUNT = BleConstants.EMG_CHANNEL_COUNT
EMG_RAW_MIDPOINT = BleConstants.EMG_RAW_MIDPOINT
EMG_UV_SCALE = BleConstants.EMG_UV_SCALE

__all__ = [
    "DEFAULT_MOCK_DEVICE_ID",
    "EMG_CHANNEL_COUNT",
    "EMG_RAW_MIDPOINT",
    "EMG_UV_SCALE",
    "VALID_NORMALIZE_MODES",
    "VALID_NOTCH_STRATEGIES",
    "VALID_NOTCH_WIDTH_MODES",
    "VALID_RECTIFY_MODES",
    "VALID_SOURCE_KINDS",
    "VALID_UPDATE_STRATEGIES",
    "BandpassStage",
    "BleConnectionPhase",
    "BleConstants",
    "BleDeviceConfig",
    "BleDiscoveredDevice",
    "BleGattCommandBuilder",
    "BleGattTransport",
    "BleLinkDiagnostics",
    "BleakEmgSource",
    "BleakGattTransport",
    "EmgBatch",
    "EmgDeviceSource",
    "EmgPacketParser",
    "EmgPipeline",
    "EmgPipelineConfig",
    "EmgQualityMetrics",
    "EmgSample",
    "EmgSourceKind",
    "EmgStage",
    "EmgStreamDiagnostics",
    "Fad3Segment",
    "FilterEpochEvent",
    "MockEmgSource",
    "MockWaveformConfig",
    "NormalizeMode",
    "NormalizeStage",
    "NotchStage",
    "NotchStrategy",
    "NotchWidthMode",
    "RectifyMode",
    "RectifyStage",
    "SimulatedBleGattTransport",
    "SosFilterStage",
    "UpdateStrategy",
    "calculate_reconnect_backoff_ms",
    "encode_fad3_packet",
    "filter_and_rank_discovered_devices",
    "fuse_sos_stages",
    "raw_uint16_to_uv",
    "uv_to_raw_uint16",
    "validate_sample_rate_hz",
]
