"""Cross-platform single-camera capture sources (V4L2/MSMF/AVFoundation + 30-120Hz synthetic)."""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any

import cv2
import numpy as np

from emg_client.config.models import ConfigValidationError, VisionConfig
from emg_client.platform_adapters.base import CameraAdapter, CameraDeviceInfo
from emg_client.platform_adapters.registry import get_platform_bundle
from emg_client.vision.contracts import CameraNegotiatedProfile, VisionFramePacket


def decode_fourcc(fourcc_int: int) -> str:
    """Decode an OpenCV 32-bit FOURCC integer into a 4-character ASCII code."""
    if fourcc_int <= 0:
        return "RAW"
    chars: list[str] = []
    for shift in range(4):
        byte_val = (fourcc_int >> (8 * shift)) & 0xFF
        if 32 <= byte_val <= 126:
            chars.append(chr(byte_val))
        else:
            return "RAW"
    code = "".join(chars).strip()
    return code if code else "RAW"


class CameraFrameSource(ABC):
    """Abstract single-camera capture source with cross-session handle keep-alive (REQ-004)."""

    @property
    @abstractmethod
    def camera_id(self) -> str:
        """Return camera identifier (reserved for multi-camera extension per DEC-005)."""

    @property
    @abstractmethod
    def source_kind(self) -> str:
        """Return 'opencv' or 'synthetic'."""

    @property
    @abstractmethod
    def is_open(self) -> bool:
        """Return True if the underlying camera handle is currently open."""

    @property
    @abstractmethod
    def is_streaming(self) -> bool:
        """Return True if a capture session is currently active."""

    @property
    @abstractmethod
    def open_count(self) -> int:
        """Return number of times the underlying device handle was opened."""

    @property
    @abstractmethod
    def session_start_count(self) -> int:
        """Return number of capture sessions started on this source."""

    @property
    @abstractmethod
    def session_stop_count(self) -> int:
        """Return number of capture sessions stopped on this source."""

    @property
    @abstractmethod
    def negotiated_profile(self) -> CameraNegotiatedProfile | None:
        """Return the negotiated camera hardware profile once opened."""

    @abstractmethod
    def open(self) -> CameraNegotiatedProfile:
        """Open the underlying camera device handle if not already open."""

    @abstractmethod
    def start_session(self) -> CameraNegotiatedProfile:
        """Start streaming frames for a collection session (reuses open handle if already open)."""

    @abstractmethod
    def stop_session(self) -> None:
        """Pause session streaming while keeping the underlying camera handle open."""

    @abstractmethod
    def read_frame(self) -> VisionFramePacket | None:
        """Grab one RGB frame stamped with host time.monotonic_ns()."""

    @abstractmethod
    def close(self) -> None:
        """Release the underlying camera device handle."""


class OpenCvCameraSource(CameraFrameSource):
    """Cross-platform OpenCV camera source with MJPEG negotiation and cross-session keep-alive."""

    def __init__(
        self,
        *,
        camera_id: str = "cam0",
        device_index: int = 0,
        device_path: str | None = None,
        width: int = 1920,
        height: int = 1080,
        target_fps: float = 30.0,
        prefer_mjpeg: bool = True,
        camera_adapter: CameraAdapter | None = None,
        capture_factory: Callable[[str | int, int], Any] | None = None,
    ) -> None:
        self._camera_id = camera_id
        self._device_index = int(device_index)
        self._explicit_device_path = device_path
        self._requested_width = int(width)
        self._requested_height = int(height)
        self._requested_fps = float(target_fps)
        self._prefer_mjpeg = bool(prefer_mjpeg)
        self._adapter = camera_adapter or get_platform_bundle().camera
        self._capture_factory = capture_factory

        self._cap: Any | None = None
        self._profile: CameraNegotiatedProfile | None = None
        self._is_open = False
        self._is_streaming = False
        self._open_count = 0
        self._session_start_count = 0
        self._session_stop_count = 0
        self._seq_num = 0

    @property
    def camera_id(self) -> str:
        return self._camera_id

    @property
    def source_kind(self) -> str:
        return "opencv"

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def is_streaming(self) -> bool:
        return self._is_streaming

    @property
    def open_count(self) -> int:
        return self._open_count

    @property
    def session_start_count(self) -> int:
        return self._session_start_count

    @property
    def session_stop_count(self) -> int:
        return self._session_stop_count

    @property
    def negotiated_profile(self) -> CameraNegotiatedProfile | None:
        return self._profile

    def _resolve_device_target(self) -> tuple[str | int, str | None, int]:
        """Resolve stable device path or index via CameraAdapter.discover_devices()."""
        if self._explicit_device_path:
            return self._explicit_device_path, self._explicit_device_path, self._device_index

        discovered: list[CameraDeviceInfo] = self._adapter.discover_devices()
        matched: CameraDeviceInfo | None = None
        for dev in discovered:
            if dev.camera_id == self._camera_id or dev.device_index == self._device_index:
                matched = dev
                break
        if matched is None and discovered:
            matched = discovered[0]

        if matched is not None:
            if matched.device_path is not None:
                return matched.device_path, matched.device_path, matched.device_index
            return matched.device_index, None, matched.device_index

        return self._device_index, None, self._device_index

    def open(self) -> CameraNegotiatedProfile:
        """Open camera handle and negotiate MJPEG / resolution / FPS if not already open."""
        if self._is_open and self._cap is not None and self._profile is not None:
            return self._profile

        target, resolved_path, resolved_index = self._resolve_device_target()
        api_pref = self._adapter.preferred_opencv_api_preference()
        backend_name = self._adapter.backend_name()

        if self._capture_factory is not None:
            cap = self._capture_factory(target, api_pref)
        else:
            cap = cv2.VideoCapture(target, api_pref)

        if cap is None or not cap.isOpened():
            if cap is not None:
                try:
                    cap.release()
                except Exception:
                    pass
            raise RuntimeError(
                f"Failed to open camera {self._camera_id!r} "
                f"(target={target!r}, backend={backend_name})"
            )

        requested_fourcc = "MJPG" if self._prefer_mjpeg else "RAW"
        mjpg_fourcc = cv2.VideoWriter_fourcc(*"MJPG")

        # Keep driver internal buffer shallow to avoid stale frame lag
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        except Exception:
            pass

        if self._prefer_mjpeg:
            cap.set(cv2.CAP_PROP_FOURCC, mjpg_fourcc)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._requested_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._requested_height)
        if self._prefer_mjpeg:
            # Re-assert MJPG after resolution change on V4L2/MSMF drivers
            cap.set(cv2.CAP_PROP_FOURCC, mjpg_fourcc)
        cap.set(cv2.CAP_PROP_FPS, self._requested_fps)

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or self._requested_width)
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or self._requested_height)
        actual_fps = float(cap.get(cv2.CAP_PROP_FPS) or self._requested_fps)
        actual_fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC) or 0)
        actual_fourcc = decode_fourcc(actual_fourcc_int)

        self._cap = cap
        self._is_open = True
        self._open_count += 1
        self._profile = CameraNegotiatedProfile(
            camera_id=self._camera_id,
            device_index=resolved_index,
            device_path=resolved_path,
            backend_name=backend_name,
            requested_width=self._requested_width,
            requested_height=self._requested_height,
            requested_fps=self._requested_fps,
            requested_fourcc=requested_fourcc,
            actual_width=actual_w,
            actual_height=actual_h,
            actual_fps=actual_fps,
            actual_fourcc=actual_fourcc,
            is_mjpeg=(actual_fourcc.upper() == "MJPG"),
            open_count=self._open_count,
        )
        return self._profile

    def start_session(self) -> CameraNegotiatedProfile:
        was_already_open = self._is_open and self._cap is not None
        profile = self.open()
        if was_already_open and self._cap is not None:
            # Flush single stale driver buffer frame on session resume without reopening device
            try:
                self._cap.grab()
            except Exception:
                pass
        self._is_streaming = True
        self._session_start_count += 1
        return profile

    def stop_session(self) -> None:
        if self._is_streaming:
            self._is_streaming = False
            self._session_stop_count += 1

    def read_frame(self) -> VisionFramePacket | None:
        if not self._is_open or not self._is_streaming or self._cap is None:
            return None

        ok, frame_bgr = self._cap.read()
        t_mono_ns = time.monotonic_ns()
        if not ok or frame_bgr is None:
            return None

        if frame_bgr.ndim == 3 and frame_bgr.shape[2] == 3:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        else:
            frame_rgb = np.ascontiguousarray(frame_bgr, dtype=np.uint8)

        self._seq_num += 1
        return VisionFramePacket(
            camera_id=self._camera_id,
            seq_num=self._seq_num,
            t_host_mono_ns=t_mono_ns,
            timestamp_s=t_mono_ns / 1_000_000_000.0,
            frame_rgb=frame_rgb,
            width=int(frame_rgb.shape[1]),
            height=int(frame_rgb.shape[0]),
            synthetic_hand_present=None,
        )

    def close(self) -> None:
        self._is_streaming = False
        self._is_open = False
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None


class SyntheticCameraSource(CameraFrameSource):
    """Deterministic 30-120Hz synthetic camera source with constant memory footprint."""

    def __init__(
        self,
        *,
        camera_id: str = "cam0",
        device_index: int = 0,
        width: int = 640,
        height: int = 480,
        target_fps: float = 120.0,
        realtime_pacing: bool = False,
        no_hand_every_n: int = 0,
    ) -> None:
        self._camera_id = camera_id
        self._device_index = int(device_index)
        self._width = int(width)
        self._height = int(height)
        self._target_fps = float(target_fps)
        self._realtime_pacing = bool(realtime_pacing)
        self._no_hand_every_n = int(no_hand_every_n)

        self._is_open = False
        self._is_streaming = False
        self._open_count = 0
        self._session_start_count = 0
        self._session_stop_count = 0
        self._seq_num = 0
        self._profile: CameraNegotiatedProfile | None = None
        self._next_frame_mono_ns: int = 0

        # Pre-allocate two reusable RGB frame buffers to guarantee zero memory growth
        self._frame_buffers: tuple[np.ndarray, np.ndarray] | None = None

    @property
    def camera_id(self) -> str:
        return self._camera_id

    @property
    def source_kind(self) -> str:
        return "synthetic"

    @property
    def is_open(self) -> bool:
        return self._is_open

    @property
    def is_streaming(self) -> bool:
        return self._is_streaming

    @property
    def open_count(self) -> int:
        return self._open_count

    @property
    def session_start_count(self) -> int:
        return self._session_start_count

    @property
    def session_stop_count(self) -> int:
        return self._session_stop_count

    @property
    def negotiated_profile(self) -> CameraNegotiatedProfile | None:
        return self._profile

    def open(self) -> CameraNegotiatedProfile:
        if self._is_open and self._profile is not None:
            return self._profile

        buf0 = np.full((self._height, self._width, 3), 240, dtype=np.uint8)
        buf1 = np.full((self._height, self._width, 3), 240, dtype=np.uint8)
        self._frame_buffers = (buf0, buf1)
        self._is_open = True
        self._open_count += 1
        self._profile = CameraNegotiatedProfile(
            camera_id=self._camera_id,
            device_index=self._device_index,
            device_path=f"synthetic://{self._camera_id}",
            backend_name="synthetic",
            requested_width=self._width,
            requested_height=self._height,
            requested_fps=self._target_fps,
            requested_fourcc="MJPG",
            actual_width=self._width,
            actual_height=self._height,
            actual_fps=self._target_fps,
            actual_fourcc="MJPG",
            is_mjpeg=True,
            open_count=self._open_count,
        )
        return self._profile

    def start_session(self) -> CameraNegotiatedProfile:
        profile = self.open()
        self._is_streaming = True
        self._session_start_count += 1
        self._next_frame_mono_ns = time.monotonic_ns()
        return profile

    def stop_session(self) -> None:
        if self._is_streaming:
            self._is_streaming = False
            self._session_stop_count += 1

    def read_frame(self) -> VisionFramePacket | None:
        if not self._is_open or not self._is_streaming or self._frame_buffers is None:
            return None

        if self._realtime_pacing and self._target_fps > 0.0:
            period_ns = int(1_000_000_000.0 / self._target_fps)
            now_ns = time.monotonic_ns()
            if self._next_frame_mono_ns > now_ns:
                sleep_s = (self._next_frame_mono_ns - now_ns) / 1_000_000_000.0
                if sleep_s > 0.0:
                    time.sleep(min(sleep_s, 0.05))
            self._next_frame_mono_ns = max(now_ns, self._next_frame_mono_ns) + period_ns

        self._seq_num += 1
        t_mono_ns = time.monotonic_ns()

        buf = self._frame_buffers[self._seq_num & 1]
        # Stamp 4-byte sequence signature in top-left pixel row without allocating a new image
        buf[0, 0, 0] = self._seq_num & 0xFF
        buf[0, 0, 1] = (self._seq_num >> 8) & 0xFF
        buf[0, 0, 2] = (self._seq_num >> 16) & 0xFF

        hand_present = True
        if self._no_hand_every_n > 0 and (self._seq_num % self._no_hand_every_n == 0):
            hand_present = False

        return VisionFramePacket(
            camera_id=self._camera_id,
            seq_num=self._seq_num,
            t_host_mono_ns=t_mono_ns,
            timestamp_s=t_mono_ns / 1_000_000_000.0,
            frame_rgb=buf,
            width=self._width,
            height=self._height,
            synthetic_hand_present=hand_present,
        )

    def close(self) -> None:
        self._is_streaming = False
        self._is_open = False
        self._frame_buffers = None


def build_camera_source_from_config(
    vision_cfg: VisionConfig,
    *,
    camera_adapter: CameraAdapter | None = None,
    realtime_synthetic_pacing: bool = True,
    no_hand_every_n: int = 0,
) -> CameraFrameSource:
    """Instantiate SyntheticCameraSource or OpenCvCameraSource from VisionConfig."""
    adapter = camera_adapter or get_platform_bundle().camera
    if vision_cfg.source_kind == "synthetic":
        return SyntheticCameraSource(
            camera_id=vision_cfg.camera_id,
            device_index=vision_cfg.device_index,
            width=vision_cfg.width,
            height=vision_cfg.height,
            target_fps=float(vision_cfg.target_fps),
            realtime_pacing=realtime_synthetic_pacing,
            no_hand_every_n=no_hand_every_n,
        )
    if vision_cfg.source_kind == "opencv":
        return OpenCvCameraSource(
            camera_id=vision_cfg.camera_id,
            device_index=vision_cfg.device_index,
            device_path=vision_cfg.device_path,
            width=vision_cfg.width,
            height=vision_cfg.height,
            target_fps=float(vision_cfg.target_fps),
            prefer_mjpeg=vision_cfg.prefer_mjpeg,
            camera_adapter=adapter,
        )
    raise ConfigValidationError(f"Unsupported vision.source_kind: {vision_cfg.source_kind!r}")


__all__ = [
    "CameraFrameSource",
    "OpenCvCameraSource",
    "SyntheticCameraSource",
    "build_camera_source_from_config",
    "decode_fourcc",
]
