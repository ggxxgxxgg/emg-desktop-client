"""Motion optimization must preserve sampling evidence, controls and bounded resources."""

from __future__ import annotations

import queue
import random
import threading
from zipfile import ZipFile

import numpy as np
import pytest

from emg_client.config.models import AppConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    StatusEventType,
)
from emg_client.processes import p3_vision
from emg_client.processes.p3_vision import P3VisionRuntime
from emg_client.storage.bundle_writer import SessionBundleWriter
from emg_client.vision.gesture_state_machine import DiscreteUiSnapshot, MotionFrameDiagnostics
from emg_client.vision.motion_detector import DtNormalizedMotionDetector, MotionSampleResult
from emg_client.vision.time_alignment import EmgTimeAnchorBuffer
from tests.test_s015_motion_modes import frame


@pytest.fixture
def runtime():
    instance = P3VisionRuntime(
        AppConfig(), queue.Queue(), queue.Queue(),
        vision_gui_queue=queue.Queue(8), enable_shm_preview=False,
    )
    yield instance
    instance.close_resources()


def test_default_continuous_skips_motion_and_discrete_serialization(runtime, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("default continuous collection performed discrete/motion work")

    monkeypatch.setattr(runtime._motion_monitor, "update", unexpected)
    monkeypatch.setattr(runtime._motion_monitor, "update_from_landmark_frame", unexpected)
    monkeypatch.setattr(runtime._discrete_state_machine, "snapshot", unexpected)
    sample = frame(0, 0)
    runtime._on_landmark_result(sample)
    assert sample.motion_diagnostics is None
    assert runtime._motion_feedback == {}
    assert runtime._vision_gui_queue.get_nowait()["discrete_snapshot"] is None
    assert runtime.data_accounting.enqueued == 1


def test_active_empty_frame_yields_for_two_ms(runtime, monkeypatch):
    runtime._source.start_session()
    runtime._session_active = True
    monkeypatch.setattr(runtime._source, "read_frame", lambda: None)
    sleeps = []
    monkeypatch.setattr(p3_vision.time, "sleep", sleeps.append)
    assert runtime.capture_and_dispatch_once() is None
    assert sleeps == [.002]
    assert runtime._capture_errors == 1


def test_continuous_archive_has_no_unrequested_motion_trace(runtime, tmp_path):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="plain", mode="continuous")
    for i in range(20):
        f = frame(i, i / 120)
        runtime._on_landmark_result(f)
        writer.write_hand_landmark_frame(f)
    with ZipFile(writer.finalize().zip_path) as bundle:
        assert "motion_diagnostics.jsonl" not in bundle.namelist()
        assert len(bundle.read("hand_landmarks.csv").splitlines()) == 21


@pytest.mark.parametrize("mode", ["finger_wrist", "whole_hand"])
@pytest.mark.parametrize("sub_mode", ["fast_transition", "fixed_window"])
def test_discrete_uses_one_detector_and_serializes_outside_control_lock(
    runtime, monkeypatch, mode, sub_mode,
):
    cfg = runtime._config.discrete
    cfg.motion_mode, cfg.sub_mode = mode, sub_mode
    cfg.start_pause_sec = cfg.prepare_countdown_sec = .01
    runtime._prepare_session({
        "mode": "discrete", "start_host_mono_ns": 10_000_000_000,
        "config": runtime._config.to_dict(),
    })
    machine = runtime._discrete_state_machine
    machine.start(10_000_000_000)
    machine.advance_time(10_010_000_000)
    machine.advance_time(10_020_000_000)
    calls = []
    original = machine.motion_detector._update_validated_point

    def counted(*args):
        calls.append(args[1])
        return original(*args)

    def unexpected(*args):
        pytest.fail("independent tuning detector ran during discrete collection")

    monkeypatch.setattr(machine.motion_detector, "_update_validated_point", counted)
    monkeypatch.setattr(runtime._motion_monitor, "_update_validated_point", unexpected)

    def outside_lock(function):
        def checked(*args, **kwargs):
            acquired = runtime._queue_lock.acquire(blocking=False)
            assert acquired, "serialization or publication held the config lock"
            runtime._queue_lock.release()
            return function(*args, **kwargs)
        return checked

    for cls in (DiscreteUiSnapshot, MotionFrameDiagnostics, MotionSampleResult):
        monkeypatch.setattr(cls, "to_dict", outside_lock(cls.to_dict))
    monkeypatch.setattr(runtime, "_enqueue_latest_gui_update", outside_lock(
        runtime._enqueue_latest_gui_update,
    ))
    for i in range(20):
        f = frame(i, .02 + i / 120, translation=i * .02, finger=i * .01)
        runtime._on_landmark_result(f)
        assert f.motion_diagnostics["motion_mode"] == mode
        assert "live_tuning" not in f.motion_diagnostics  # no second trace/sample
    assert len(calls) == 20
    assert runtime._motion_feedback["sample"] == f.motion_diagnostics["sample"]
    assert runtime.data_accounting.enqueued == 20
    assert runtime.tracked_frame_accounting.enqueued == 20


def test_gui_publication_is_throttled_but_phase_changes_are_immediate(runtime, monkeypatch):
    clock = [1_000_000_000]
    monkeypatch.setattr(p3_vision.time, "monotonic_ns", lambda: clock[0])
    runtime._vision_gui_queue = queue.Queue(256)
    for i in range(120):
        runtime._on_landmark_result(frame(i, i / 120))
        clock[0] += 8_333_334
    assert runtime._vision_gui_queue.qsize() == 30
    assert runtime.data_accounting.enqueued == 120  # GUI throttle never throttles storage
    runtime._prepare_session({"mode": "discrete", "start_host_mono_ns": 10_000_000_000})
    runtime._discrete_state_machine.start(10_000_000_000)
    runtime._on_landmark_result(frame(0, 0))
    count = runtime._vision_gui_queue.qsize()
    runtime._on_landmark_result(frame(1, 1.01))  # START_PAUSE -> PREPARE
    assert runtime._vision_gui_queue.qsize() == count + 1


def test_active_empty_camera_keeps_ping_config_and_shutdown_responsive(runtime, monkeypatch):
    runtime._session_active, runtime._session_id = True, "empty"
    runtime._source.start_session()
    monkeypatch.setattr(runtime._source, "read_frame", lambda: None)
    worker = threading.Thread(target=runtime.run_forever)
    worker.start()
    try:
        requests = [
            ControlCommand(ControlCommandType.PING, ProcessRole.P3_VISION, "test"),
            ControlCommand(ControlCommandType.UPDATE_CONFIG, ProcessRole.P3_VISION, "test",
                           {"session_id": "empty", "motion_settings": {"image_motion_on": .3}}),
            ControlCommand(ControlCommandType.SHUTDOWN, ProcessRole.P3_VISION, "test"),
        ]
        for request in requests:
            runtime._cmd_queue.put_nowait(request)
        worker.join(timeout=2)
        assert not worker.is_alive()
        events = []
        while not runtime._status_queue.empty():
            events.append(runtime._status_queue.get_nowait())
        assert {e.event_type for e in events} >= {
            StatusEventType.PONG, StatusEventType.CONFIG_UPDATED, StatusEventType.SHUTTING_DOWN,
        }
        assert not any(e.event_type == StatusEventType.ERROR for e in events)
        assert runtime._closed
    finally:
        if worker.is_alive():
            runtime._cmd_queue.put_nowait(ControlCommand(
                ControlCommandType.SHUTDOWN, ProcessRole.P3_VISION, "test",
            ))
            worker.join(timeout=2)


@pytest.mark.parametrize("mode", ["finger_wrist", "whole_hand"])
def test_frame_extraction_is_owned_and_validated_once(mode, monkeypatch):
    detector = DtNormalizedMotionDetector(motion_mode=mode)

    def unexpected(*args):
        pytest.fail("already validated frame features were coerced again")

    monkeypatch.setattr(detector, "_coerce_point_3d", unexpected)
    f = frame(0, 0)
    detector.update_from_landmark_frame(f)
    f.world_landmarks_m[:] = 999
    f.norm_landmarks_xy[:] = 999
    assert detector.update_from_landmark_frame(frame(1, 1 / 120)).raw_velocity_m_s == 0


def test_anchor_cursor_retains_sorted_live_window_and_exact_mapping():
    buffer = EmgTimeAnchorBuffer(max_anchors=8)
    expected = {}
    rng = random.Random(36)
    for i in range(2000):
        host = max(0, i - rng.randrange(20)) * 20_000_000
        emg = host * 1.0002e-9 + 1
        buffer.record_anchor(host, emg)
        expected[host] = emg
        expected = dict(sorted(expected.items())[-8:])
        assert [(a.t_host_mono_ns, a.emg_timestamp_s) for a in buffer.snapshot_anchors()] == (
            list(expected.items())
        )
        assert buffer.anchor_count == len(expected)
        assert len(buffer._host_ns) < 16  # physical, not just logical, memory is bounded
        for query in (0, host, host + 10_000_000, i * 20_000_000):
            left, right = buffer.find_bracketing_anchors(query)
            assert left.t_host_mono_ns in expected and right.t_host_mono_ns in expected
            mapped = query * 1.0002e-9 + 1
            if len(expected) == 1:
                only = next(iter(expected))
                mapped = expected[only] + (query - only) * 1e-9
            # Long extrapolation from two close anchors amplifies float slope rounding.
            assert buffer.map_host_ns_to_emg_s(query) == pytest.approx(mapped, abs=1e-10, rel=0)
    buffer.clear(session_start_host_mono_ns=100)
    assert buffer.anchor_count == 0 and buffer.snapshot_anchors() == []
    assert buffer._start_index == 0
    assert buffer.map_host_ns_to_emg_s(1_000_000_100) == 1


def test_generic_motion_input_still_copies_mutable_caller_array():
    detector = DtNormalizedMotionDetector()
    point = np.array([0., 0., 0.])
    detector.update(point, 0)
    point[:] = 10
    assert detector.update((0, 0, 0), 33_333_333).raw_velocity_m_s == 0
