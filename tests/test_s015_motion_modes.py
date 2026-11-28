"""Separate whole-hand image motion from finger/wrist model coordinates."""

from __future__ import annotations

import json
from dataclasses import replace
from zipfile import ZipFile

import numpy as np
import pytest

from emg_client.config.models import AppConfig, ConfigValidationError, DiscreteCollectionConfig
from emg_client.storage.bundle_writer import SessionBundleWriter
from emg_client.vision.gesture_state_machine import DiscreteGestureStateMachine
from tests.test_s008_p4_storage_bundle_and_gc import _make_hand_frame


def frame(seq, seconds, *, translation=0.0, finger=0.0, scale=1.0):
    result = _make_hand_frame(seq, round((10 + seconds) * 1e9), seconds)
    result.world_landmarks_m[:] = 0
    for idx in range(21):
        result.world_landmarks_m[idx] = [idx * 0.002, idx * 0.001, 0]
    result.world_landmarks_m[8, 0] += finger  # index only, thumb unchanged
    result.norm_landmarks_xy = np.array(
        [
            [0.5 + translation + (idx % 5 - 2) * 0.02 * scale, 0.5 + (idx // 5 - 2) * 0.02 * scale]
            for idx in range(21)
        ]
    )
    return result


def detector(mode):
    return DiscreteGestureStateMachine(DiscreteCollectionConfig(motion_mode=mode)).motion_detector


@pytest.mark.parametrize("fps", [30, 60, 120])
@pytest.mark.parametrize("mode", ["whole_hand", "finger_wrist"])
def test_independent_motion_features_with_dt_normalization(fps, mode):
    det = detector(mode)
    for i in range(2 * fps):
        t = i / fps
        movement = (
            min(max(t - 0.2, 0), 0.4) * 0.8
            if mode == "whole_hand"
            else min(max(t - 0.2, 0), 0.25) * 0.24
        )
        f = frame(
            i,
            t,
            translation=movement if mode == "whole_hand" else 0,
            finger=movement if mode == "finger_wrist" else 0,
        )
        det.update_from_landmark_frame(f)
    assert det.get_window_result().latched
    assert det.motion_mode == mode
    assert det.metric_unit == ("image/s" if mode == "whole_hand" else "m/s")


def test_whole_hand_ignores_internal_finger_motion_and_fingers_ignore_image_translation():
    for mode in ("whole_hand", "finger_wrist"):
        det = detector(mode)
        for i in range(60):
            det.update_from_landmark_frame(
                frame(
                    i,
                    i / 30,
                    translation=i / 100 if mode == "finger_wrist" else 0,
                    finger=i / 100 if mode == "whole_hand" else 0,
                )
            )
        assert not det.get_window_result().latched
        assert det.peak_velocity_m_s == 0


def test_whole_hand_depth_proxy_has_explicit_unit():
    det = detector("whole_hand")
    for i in range(60):
        t = i / 30
        det.update_from_landmark_frame(frame(i, t, scale=np.exp(min(max(t - 0.2, 0), 0.4))))
    assert det.get_window_result().latched
    assert det.metric_unit == "image/s"


def test_tracking_loss_is_not_a_successful_stop():
    det = detector("finger_wrist")
    for i in range(20):
        det.update_from_landmark_frame(frame(i, i / 30, finger=i * 0.02))
    for i in range(20, 50):
        absent = frame(i, i / 30)
        absent.hand_detected = False
        det.update_from_landmark_frame(absent)
    assert not det.get_window_result().latched
    det.update_from_landmark_frame(frame(50, 50 / 30, finger=0.5))
    assert det.smoothed_velocity_m_s == 0


def test_motion_config_roundtrip_and_validation():
    config = AppConfig()
    config.discrete.motion_mode = "whole_hand"
    config.discrete.image_motion_on = 0.25
    restored = AppConfig.from_dict(config.to_dict())
    assert restored.discrete.motion_mode == "whole_hand"
    assert detector("whole_hand").threshold_on_m_s == 0.15
    with pytest.raises(ConfigValidationError):
        replace(config.discrete, motion_mode="bad").validate()
    with pytest.raises(ConfigValidationError):
        replace(config.discrete, image_motion_on=0.01, image_motion_off=0.02).validate()


def test_trace_and_event_settings_are_preserved_in_archive(tmp_path):
    config = DiscreteCollectionConfig(
        motion_mode="whole_hand",
        start_pause_sec=0.01,
        prepare_countdown_sec=0.01,
        action_window_sec=2,
    )
    machine = DiscreteGestureStateMachine(config)
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="trace", mode="discrete")
    machine.start(10_000_000_000)
    for i in range(60):
        t = i / 30
        f = frame(i, t, translation=min(max(t - 0.2, 0), 0.4) * 0.8)
        _, _, event = machine.process_landmark_frame(f)
        writer.write_hand_landmark_frame(f)
        if event:
            writer.write_discrete_event(event)
    result = writer.finalize()
    with ZipFile(result.zip_path) as bundle:
        traces = [json.loads(s) for s in bundle.read("motion_diagnostics.jsonl").splitlines()]
        assert len(traces) == 60
        assert all(r["motion_mode"] == "whole_hand" for r in traces)
        assert any(r["sample"] and r["sample"]["latched"] for r in traces)
        assert all("feature" in r for r in traces)
        assert "whole_hand" in bundle.read("events_timing.csv").decode()
    assert machine.events[0].motion_diagnostics["metric_unit"] == "image/s"


def test_gui_motion_choice_and_parameters_are_independent_of_transition():
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    assert app is not None
    from emg_client.gui.panels.collection import CollectionTaskPanel

    panel = CollectionTaskPanel(DiscreteCollectionConfig())
    panel.motion_mode.setCurrentIndex(panel.motion_mode.findData("whole_hand"))
    assert panel.config.motion_mode == "finger_wrist"  # draft, explicitly apply in controller
    assert panel.motion_section.values()["motion_mode"] == "whole_hand"
    assert panel.config.sub_mode == "fast_transition"
    panel.sub_mode.setCurrentIndex(panel.sub_mode.findData("fixed_window"))
    assert panel.motion_section.values()["motion_mode"] == "whole_hand"
    panel.set_active(True)
    assert panel.motion_mode.isEnabled()
    assert panel.motion_section.apply_button.isEnabled()
    panel.close()


def test_wrist_rotation_without_finger_flexion_is_detected():
    det = detector("finger_wrist")
    for i in range(90):
        t = i / 30
        f = frame(i, t)
        angle = min(max(t - 0.2, 0), 0.35) * np.pi / (2 * 0.35)
        rotation = np.array(
            [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
        )
        f.world_landmarks_m = f.world_landmarks_m @ rotation.T
        det.update_from_landmark_frame(f)
    assert det.get_window_result().latched


@pytest.mark.parametrize("mode", ["whole_hand", "finger_wrist"])
def test_stationary_and_reacquisition_do_not_create_motion(mode):
    det = detector(mode)
    for i in range(30):
        det.update_from_landmark_frame(frame(i, i / 30))
    assert det.peak_velocity_m_s == 0
    # No samples for a second, then a completely different tracked hand position.
    sample = det.update_from_landmark_frame(frame(31, 2, translation=0.8, finger=0.8))
    assert sample.raw_velocity_m_s == 0 and not sample.latched
    bad = frame(32, 2.03)
    bad.norm_landmarks_xy[:] = np.nan
    bad.world_landmarks_m[:] = np.nan
    sample = det.update_from_landmark_frame(bad)
    assert sample.raw_velocity_m_s == 0 and not sample.latched


def test_old_and_duplicate_frames_do_not_erase_current_motion():
    results = []
    for inject in (False, True):
        det = detector("finger_wrist")
        for i in range(60):
            f = frame(i, i / 30, finger=min(i, 14) * 0.02)
            det.update_from_landmark_frame(f)
            if inject and i == 14:
                sample = det.update_from_landmark_frame(frame(3, 0.1, finger=0.02))
                assert sample.input_status == "stale_ignored"
        results.append(det.get_window_result())
    assert results[0].latched and results[1].latched
    assert results[0].onset_host_mono_ns == results[1].onset_host_mono_ns
    assert results[0].offset_host_mono_ns == results[1].offset_host_mono_ns


@pytest.mark.parametrize("on,off", [(0.0005, 0.0001), (11, 1), (0.12345, 0.01)])
def test_unrepresentable_thresholds_are_rejected_before_gui(on, off):
    with pytest.raises(ConfigValidationError):
        DiscreteCollectionConfig(image_motion_on=on, image_motion_off=off).validate()
