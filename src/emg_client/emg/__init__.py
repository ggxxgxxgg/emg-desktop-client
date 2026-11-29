"""EMG domain package (FAD3 parser, device sources, and real-time preprocessing pipeline).

Exports are resolved on first access so spawned roles only load their own dependencies.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    "BandpassStage": ("emg_client.emg.stages", "BandpassStage"),
    "BleConnectionPhase": ("emg_client.emg.ble_source", "BleConnectionPhase"),
    "BleConstants": ("emg_client.emg.contracts", "BleConstants"),
    "BleDeviceConfig": ("emg_client.emg.contracts", "BleDeviceConfig"),
    "BleDiscoveredDevice": ("emg_client.emg.ble_source", "BleDiscoveredDevice"),
    "BleGattCommandBuilder": ("emg_client.emg.contracts", "BleGattCommandBuilder"),
    "BleGattTransport": ("emg_client.emg.ble_source", "BleGattTransport"),
    "BleLinkDiagnostics": ("emg_client.emg.ble_source", "BleLinkDiagnostics"),
    "BleakEmgSource": ("emg_client.emg.ble_source", "BleakEmgSource"),
    "BleakGattTransport": ("emg_client.emg.ble_source", "BleakGattTransport"),
    "DEFAULT_MOCK_DEVICE_ID": ("emg_client.emg.mock_source", "DEFAULT_MOCK_DEVICE_ID"),
    "EMG_CHANNEL_COUNT": ("emg_client.emg.contracts", "BleConstants.EMG_CHANNEL_COUNT"),
    "EMG_RAW_MIDPOINT": ("emg_client.emg.contracts", "BleConstants.EMG_RAW_MIDPOINT"),
    "EMG_UV_SCALE": ("emg_client.emg.contracts", "BleConstants.EMG_UV_SCALE"),
    "EmgBatch": ("emg_client.emg.contracts", "EmgBatch"),
    "EmgDeviceSource": ("emg_client.emg.source", "EmgDeviceSource"),
    "EmgPacketParser": ("emg_client.emg.parser", "EmgPacketParser"),
    "EmgPipeline": ("emg_client.emg.pipeline", "EmgPipeline"),
    "EmgPipelineConfig": ("emg_client.emg.filter_config", "EmgPipelineConfig"),
    "EmgQualityMetrics": ("emg_client.emg.contracts", "EmgQualityMetrics"),
    "EmgSample": ("emg_client.emg.contracts", "EmgSample"),
    "EmgSourceKind": ("emg_client.emg.contracts", "EmgSourceKind"),
    "EmgStage": ("emg_client.emg.stages", "EmgStage"),
    "EmgStreamDiagnostics": ("emg_client.emg.contracts", "EmgStreamDiagnostics"),
    "Fad3Segment": ("emg_client.emg.parser", "Fad3Segment"),
    "FilterEpochEvent": ("emg_client.emg.filter_config", "FilterEpochEvent"),
    "MockEmgSource": ("emg_client.emg.mock_source", "MockEmgSource"),
    "MockWaveformConfig": ("emg_client.emg.mock_source", "MockWaveformConfig"),
    "NormalizeMode": ("emg_client.emg.filter_config", "NormalizeMode"),
    "NormalizeStage": ("emg_client.emg.stages", "NormalizeStage"),
    "NotchStage": ("emg_client.emg.stages", "NotchStage"),
    "NotchStrategy": ("emg_client.emg.filter_config", "NotchStrategy"),
    "NotchWidthMode": ("emg_client.emg.filter_config", "NotchWidthMode"),
    "RectifyMode": ("emg_client.emg.filter_config", "RectifyMode"),
    "RectifyStage": ("emg_client.emg.stages", "RectifyStage"),
    "SimulatedBleGattTransport": ("emg_client.emg.ble_source", "SimulatedBleGattTransport"),
    "SosFilterStage": ("emg_client.emg.stages", "SosFilterStage"),
    "UpdateStrategy": ("emg_client.emg.filter_config", "UpdateStrategy"),
    "VALID_NORMALIZE_MODES": ("emg_client.emg.filter_config", "VALID_NORMALIZE_MODES"),
    "VALID_NOTCH_STRATEGIES": ("emg_client.emg.filter_config", "VALID_NOTCH_STRATEGIES"),
    "VALID_NOTCH_WIDTH_MODES": ("emg_client.emg.filter_config", "VALID_NOTCH_WIDTH_MODES"),
    "VALID_RECTIFY_MODES": ("emg_client.emg.filter_config", "VALID_RECTIFY_MODES"),
    "VALID_SOURCE_KINDS": ("emg_client.emg.contracts", "VALID_SOURCE_KINDS"),
    "VALID_UPDATE_STRATEGIES": ("emg_client.emg.filter_config", "VALID_UPDATE_STRATEGIES"),
    "calculate_reconnect_backoff_ms": (
        "emg_client.emg.ble_source",
        "calculate_reconnect_backoff_ms",
    ),
    "encode_fad3_packet": ("emg_client.emg.parser", "encode_fad3_packet"),
    "filter_and_rank_discovered_devices": (
        "emg_client.emg.ble_source",
        "filter_and_rank_discovered_devices",
    ),
    "fuse_sos_stages": ("emg_client.emg.stages", "fuse_sos_stages"),
    "raw_uint16_to_uv": ("emg_client.emg.parser", "raw_uint16_to_uv"),
    "uv_to_raw_uint16": ("emg_client.emg.parser", "uv_to_raw_uint16"),
    "validate_sample_rate_hz": ("emg_client.emg.contracts", "validate_sample_rate_hz"),
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module, attribute = _EXPORTS[name]
    value = import_module(module)
    for part in attribute.split("."):
        value = getattr(value, part)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
