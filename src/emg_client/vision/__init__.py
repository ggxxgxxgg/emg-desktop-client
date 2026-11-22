"""Vision domain package (30-120Hz capture, zero-lag SHM preview, MediaPipe, video & backfill)."""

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
from emg_client.vision.offline_backfill import (
    OfflineBackfillSummary,
    OfflineLandmarkBackfiller,
    iter_recorded_video_frames,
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
from emg_client.vision.video_recorder import (
    DEFAULT_CODEC_CANDIDATES,
    FRAME_INDEX_CSV_COLUMNS,
    RAW_FALLBACK_HEADER_STRUCT,
    RAW_FALLBACK_MAGIC,
    FrameTimestampRecord,
    StreamingVideoRecorder,
    VideoRecordingSummary,
    iter_frame_timestamp_records,
    load_frame_timestamp_records,
)

__all__ = [
    "CallableAugmentationHook",
    "CameraFrameSource",
    "CameraNegotiatedProfile",
    "CaptureQuality",
    "CaptureQualityState",
    "DEFAULT_CODEC_CANDIDATES",
    "DEFAULT_SHM_PREVIEW_NAME",
    "DataAugmentationHook",
    "EDGE_MARGIN",
    "EXPECTED_HAND_LANDMARKER_SHA256",
    "FINGER_GROUPS",
    "FRAME_INDEX_CSV_COLUMNS",
    "FrameTimestampRecord",
    "HAND_LANDMARK_COUNT",
    "HAND_LANDMARK_CSV_COLUMNS",
    "HandLandmarkFrame",
    "LOW_FPS_THRESHOLD",
    "LandmarkDetectorBackend",
    "MediaPipeHandRunner",
    "MediaPipeTasksBackend",
    "NoOpAugmentationHook",
    "OfflineBackfillSummary",
    "OfflineLandmarkBackfiller",
    "OpenCvCameraSource",
    "RAW_FALLBACK_HEADER_STRUCT",
    "RAW_FALLBACK_MAGIC",
    "RawHandDetection",
    "SharedMemoryPreviewReader",
    "SharedMemoryPreviewWriter",
    "SimulatedDetectorBackend",
    "StreamingVideoRecorder",
    "SyntheticCameraSource",
    "TOTAL_LANDMARKS",
    "VideoRecordingSummary",
    "VisionFramePacket",
    "VisionStreamDiagnostics",
    "WEAK_SCORE_THRESHOLD",
    "apply_continuous_hook_if_enabled",
    "apply_discrete_hook_if_enabled",
    "build_camera_source_from_config",
    "decode_fourcc",
    "is_edge_point",
    "iter_frame_timestamp_records",
    "iter_recorded_video_frames",
    "load_frame_timestamp_records",
    "load_hand_landmarker_model_bytes",
    "resolve_hand_landmarker_model_path",
]
