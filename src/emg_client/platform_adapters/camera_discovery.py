"""Native camera enumeration using the same device order as OpenCV's backends.

Native identifiers are kept in a filename-safe camera ID. OpenCV's MSMF and
AVFoundation capture APIs take a backend-local index, not these identifiers.
"""

from __future__ import annotations

import hashlib

from emg_client.platform_adapters.base import CameraDeviceInfo


def _camera_id(platform: str, native_id: str) -> str:
    if not native_id:
        raise RuntimeError(f"{platform} camera did not provide a device identifier")
    # IDs also appear in recording filenames and CSV rows; raw Windows symbolic
    # links contain path separators and characters that cannot be used there.
    digest = hashlib.sha256(native_id.encode("utf-8")).hexdigest()[:24]
    return f"{platform}-{digest}"


def discover_windows_cameras() -> list[CameraDeviceInfo]:
    """Enumerate MSMF devices without opening capture streams.

    cv2-enumerate-cameras uses MFEnumDeviceSources, as OpenCV 4.13 MSMF does.
    Passing CAP_MSMF explicitly returns local indices without CAP_ANY offsets.
    """
    from cv2_enumerate_cameras import enumerate_cameras

    return [
        CameraDeviceInfo(
            camera_id=_camera_id("windows", camera.path),
            device_index=camera.index,
            display_name=camera.name or f"Windows Camera {camera.index + 1}",
            device_path=None,
            backend_name="msmf",
        )
        for camera in enumerate_cameras(1400)
    ]


def discover_macos_cameras() -> list[CameraDeviceInfo]:
    """Mirror OpenCV 4.13 AVFoundation's Video + Muxed device enumeration.

    A newer discovery-session API can expose a different device set, so its
    list indices must not be used to open this OpenCV backend.
    """
    import AVFoundation
    import Foundation

    # Deliver pending hardware notifications before refreshing the device list.
    Foundation.NSRunLoop.currentRunLoop().runUntilDate_(
        Foundation.NSDate.dateWithTimeIntervalSinceNow_(0)
    )
    devices = list(AVFoundation.AVCaptureDevice.devicesWithMediaType_(
        AVFoundation.AVMediaTypeVideo
    ))
    devices.extend(AVFoundation.AVCaptureDevice.devicesWithMediaType_(
        AVFoundation.AVMediaTypeMuxed
    ))
    devices.sort(key=lambda device: str(device.uniqueID()))
    return [
        CameraDeviceInfo(
            camera_id=_camera_id("macos", str(device.uniqueID())),
            device_index=index,
            display_name=str(device.localizedName()) or f"macOS Camera {index + 1}",
            device_path=None,
            backend_name="avfoundation",
        )
        for index, device in enumerate(devices)
    ]
