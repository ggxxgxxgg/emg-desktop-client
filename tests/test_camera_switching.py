"""Switch real camera selections and Mock without opening physical devices."""

from __future__ import annotations

import errno
import os
import queue
import sys
import uuid
from dataclasses import asdict
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import ControlCommand
from emg_client.contracts.ipc import ControlCommandType as Command
from emg_client.contracts.ipc import ProcessRole as Role
from emg_client.contracts.ipc import StatusEventType as Event
from emg_client.processes import p3_vision
from emg_client.vision import shm_preview
from emg_client.vision.mediapipe_runner import SimulatedDetectorBackend
from emg_client.vision.shm_preview import SharedMemoryPreviewReader, SharedMemoryPreviewWriter


@pytest.fixture
def darwin_shared_memory_limit(monkeypatch):
    posix = pytest.importorskip("_posixshmem")
    monkeypatch.setattr(shm_preview, "sys", SimpleNamespace(
        platform="darwin", version_info=sys.version_info,
    ))
    # XNU accepts at most 31 bytes, including the leading slash. Enforce the
    # native boundary on Linux too, so long preview names cannot regress in CI.
    for operation in ("shm_open", "shm_unlink"):
        original = getattr(posix, operation)

        def limited(name, *args, _original=original, **kwargs):
            if len(os.fsencode(name)) > 31:
                raise OSError(errno.ENAMETOOLONG, "Shared memory name too long", name)
            return _original(name, *args, **kwargs)

        monkeypatch.setattr(posix, operation, limited)


@pytest.mark.parametrize("prefix", [None, "preview_", "预览_" * 5])
def test_darwin_preview_name_round_trips_and_unlinks(
    darwin_shared_memory_limit, prefix,
):
    configured_name = prefix + uuid.uuid4().hex if prefix else "p_" + uuid.uuid4().hex[:12]
    frame = np.full((6, 8, 3), 73, dtype=np.uint8)
    with SharedMemoryPreviewWriter(configured_name, width=8, height=6) as writer:
        assert len(os.fsencode("/" + writer.name)) <= 31
        if prefix is None:
            assert writer.name == configured_name
        writer.publish_frame(frame)
        for name in (configured_name, writer.name):
            with SharedMemoryPreviewReader(name) as reader:
                assert reader.name == writer.name
                assert np.array_equal(reader.read_latest()[1], frame)
    with pytest.raises(FileNotFoundError):
        SharedMemoryPreviewReader(configured_name)


def test_darwin_camera_resize_retries_collision_with_a_fresh_readable_name(
    tmp_path, monkeypatch, darwin_shared_memory_limit,
):
    config = AppConfig(data_root_dir=str(tmp_path))
    config.vision.width, config.vision.height = 64, 48
    config.vision.shm_preview_name = "resize_" + uuid.uuid4().hex
    statuses = queue.Queue()
    runtime = p3_vision.P3VisionRuntime(
        config, queue.Queue(), statuses, async_inference=False,
    )
    reader = None

    def prepare(vision):
        runtime.handle_command(ControlCommand(
            Command.PREPARE_CAMERA, Role.P3_VISION, uuid.uuid4().hex,
            {"vision_config": vision},
        ))
        event = statuses.get(timeout=2)
        assert event.event_type == Event.CAMERA_PREPARED, event.payload
        return event.payload["shm_preview_name"]

    try:
        previous_name = prepare(asdict(config.vision))
        reader = SharedMemoryPreviewReader(previous_name)
        assert reader.read_latest()[0].width == 64
        attempts = []

        def collide_once(*args, **kwargs):
            attempts.append(kwargs["name"])
            if len(attempts) == 1:
                raise FileExistsError("Simulated existing preview segment")
            return SharedMemoryPreviewWriter(*args, **kwargs)

        monkeypatch.setattr(p3_vision, "SharedMemoryPreviewWriter", collide_once)
        current_name = prepare(dict(asdict(config.vision), width=96, height=72))
        assert len(attempts) == 2 and attempts[0] != attempts[1]
        assert current_name != previous_name
        assert len(os.fsencode("/" + current_name)) <= 31
        with SharedMemoryPreviewReader(current_name) as current:
            header, pixels = current.read_latest()
            assert (header.width, header.height) == (96, 72)
            assert pixels.shape == (72, 96, 3)
        assert reader.read_header().width == 64
    finally:
        if reader is not None:
            reader.close()
        runtime.close_resources()


def test_mock_camera_a_camera_b_mock_releases_devices_and_locks_during_collection(
    tmp_path, monkeypatch,
):
    captures = []
    detector_sources = []
    paths = ("/dev/video3", "/dev/video5")

    class FakeCapture:
        def __init__(self, target, backend):
            assert target in paths
            assert all(capture.released for capture in captures)
            self.target = target
            self.backend = backend
            self.released = False
            self.props = {}
            self.marker = 30 if target == paths[0] else 90
            captures.append(self)

        def isOpened(self):
            return not self.released

        def set(self, key, value):
            self.props[key] = value
            return True

        def get(self, key):
            return self.props.get(key, 0)

        def grab(self):
            return not self.released

        def retrieve(self):
            shape = (
                int(self.props[cv2.CAP_PROP_FRAME_HEIGHT]),
                int(self.props[cv2.CAP_PROP_FRAME_WIDTH]),
                3,
            )
            return True, np.full(shape, self.marker, dtype=np.uint8)

        def release(self):
            self.released = True

    def detector_factory(config, **kwargs):
        detector_sources.append(config.source_kind)
        return SimulatedDetectorBackend()

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    monkeypatch.setattr(p3_vision, "build_detector_backend_from_config", detector_factory)
    config = AppConfig(data_root_dir=str(tmp_path))
    config.vision.width, config.vision.height = 64, 48
    config.vision.shm_preview_name = "camera_switch_" + uuid.uuid4().hex
    mock = asdict(config.vision)
    camera_a = dict(mock, source_kind="opencv", camera_id="cam1", device_index=3,
                    device_path=paths[0])
    camera_b = dict(mock, source_kind="opencv", camera_id="cam2", device_index=5,
                    device_path=paths[1])
    statuses = queue.Queue()
    runtime = p3_vision.P3VisionRuntime(
        config, queue.Queue(), statuses,
        realtime_synthetic_pacing=False, async_inference=False,
    )

    def send(kind, payload):
        runtime.handle_command(ControlCommand(kind, Role.P3_VISION, uuid.uuid4().hex, payload))
        return statuses.get(timeout=2)

    def prepare(vision, marker=None):
        event = send(Command.PREPARE_CAMERA, {"vision_config": vision})
        assert event.event_type == Event.CAMERA_PREPARED, event.payload
        assert event.payload["camera_id"] == vision["camera_id"]
        assert event.payload["source_kind"] == vision["source_kind"]
        assert runtime.source.is_open and runtime.source.is_streaming
        with SharedMemoryPreviewReader(name=event.payload["shm_preview_name"]) as preview:
            header, pixels = preview.read_latest()
            assert (header.width, header.height) == (64, 48)
            if marker is not None:
                assert np.all(pixels == marker)
        return runtime.source

    try:
        initial_mock = prepare(mock)
        assert not captures
        source_a = prepare(camera_a, marker=30)
        assert not initial_mock.is_open and not initial_mock.is_streaming
        assert captures[0].target == paths[0]

        started = send(Command.START_SESSION, {"session_id": "camera-selection"})
        assert started.event_type == Event.SESSION_STARTED
        rejected = send(Command.PREPARE_CAMERA, {"vision_config": camera_b})
        assert rejected.event_type == Event.ERROR
        assert "Stop collection" in rejected.payload["error"]
        assert runtime.session_active and runtime.source is source_a
        assert source_a.is_streaming and not captures[0].released
        assert len(captures) == 1
        assert runtime.capture_and_dispatch_once().camera_id == camera_a["camera_id"]

        stopping = send(Command.STOP_SESSION, {"session_id": "camera-selection"})
        assert stopping.event_type == Event.SESSION_STOPPING
        runtime._stop_thread.join(timeout=2)
        assert not runtime._stop_thread.is_alive()
        stopped = statuses.get(timeout=2)
        assert stopped.event_type == Event.SESSION_STOPPED
        assert stopped.payload["session_success"]

        source_b = prepare(camera_b, marker=90)
        assert not source_a.is_open and not source_a.is_streaming
        assert captures[0].released and captures[1].target == paths[1]
        final_mock = prepare(mock)
        assert not source_b.is_open and not source_b.is_streaming
        assert captures[1].released and len(captures) == 2
        assert final_mock.source_kind == "synthetic"
        assert runtime.capture_and_dispatch_once().synthetic_hand_present is True
        assert detector_sources == ["synthetic", "opencv", "synthetic"]
    finally:
        runtime.close_resources()
    assert not runtime.source.is_open
    assert all(capture.released for capture in captures)
