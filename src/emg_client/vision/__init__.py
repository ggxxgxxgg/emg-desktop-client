"""Vision domain package (30-120Hz camera capture, zero-lag SHM preview, MediaPipe tasks)."""

from __future__ import annotations

from emg_client.vision.augmentation_hook import (
    CallableAugmentationHook,
    DataAugmentationHook,
    NoOpAugmentationHook,
    apply_continuous_hook_if_enabled,
    apply_discrete_hook_if_enabled,
)
from emg_client.vision.capture import (
    CameraFrameSource,
    OpenCvCameraSource,
    SyntheticCameraSource,
    build_camera_source_from_config,
    decode_fourcc,
)
from emg_client.vision.contracts import (
    HAND_LANDMARK_COUNT,
    HAND_LANDMARK_CSV_COLUMNS,
    CameraNegotiatedProfile,
    HandLandmarkFrame,
    VisionFramePacket,
    VisionStreamDiagnostics,
)
from emg_client.vision.mediapipe_runner import (
    EXPECTED_HAND_LANDMARKER_SHA256,
    LandmarkDetectorBackend,
    MediaPipeHandRunner,
    MediaPipeTasksBackend,
    RawHandDetection,
    SimulatedDetectorBackend,
    load_hand_landmarker_model_bytes,
    resolve_hand_landmarker_model_path,
)
from emg_client.vision.quality import (
    EDGE_MARGIN,
    FINGER_GROUPS,
    LOW_FPS_THRESHOLD,
    TOTAL_LANDMARKS,
    WEAK_SCORE_THRESHOLD,
    CaptureQuality,
    CaptureQualityState,
    is_edge_point,
)
from emg_client.vision.shm_preview import (
    DEFAULT_SHM_PREVIEW_NAME,
    SharedMemoryPreviewReader,
    SharedMemoryPreviewWriter,
)

__all__ = [
    "CallableAugmentationHook",
    "CameraFrameSource",
    "CameraNegotiatedProfile",
    "CaptureQuality",
    "CaptureQualityState",
    "DEFAULT_SHM_PREVIEW_NAME",
    "DataAugmentationHook",
    "EDGE_MARGIN",
    "EXPECTED_HAND_LANDMARKER_SHA256",
    "FINGER_GROUPS",
    "HAND_LANDMARK_COUNT",
    "HAND_LANDMARK_CSV_COLUMNS",
    "HandLandmarkFrame",
    "LOW_FPS_THRESHOLD",
    "LandmarkDetectorBackend",
    "MediaPipeHandRunner",
    "MediaPipeTasksBackend",
    "NoOpAugmentationHook",
    "OpenCvCameraSource",
    "RawHandDetection",
    "SharedMemoryPreviewReader",
    "SharedMemoryPreviewWriter",
    "SimulatedDetectorBackend",
    "SyntheticCameraSource",
    "TOTAL_LANDMARKS",
    "VisionFramePacket",
    "VisionStreamDiagnostics",
    "WEAK_SCORE_THRESHOLD",
    "apply_continuous_hook_if_enabled",
    "apply_discrete_hook_if_enabled",
    "build_camera_source_from_config",
    "decode_fourcc",
    "is_edge_point",
    "load_hand_landmarker_model_bytes",
    "resolve_hand_landmarker_model_path",
]
