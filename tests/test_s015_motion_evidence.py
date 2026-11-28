"""Real confirmed static regressions plus independent temporal/noise counterexamples.

The three runs were already inspected: they are regression evidence, not an unseen
accuracy evaluation. Uncertain outcomes must not be counted as correct static labels.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from emg_client.vision.motion_detector import DtNormalizedMotionDetector

TRIALS = json.loads(
    gzip.decompress((Path(__file__).parent / "fixtures/s015_motion_replay.json.gz").read_bytes())
)


def replay(trial):
    settings = trial["settings"]
    detector = DtNormalizedMotionDetector(
        motion_mode=settings["motion_mode"],
        threshold_on_m_s=settings["threshold_on"],
        threshold_off_m_s=settings["threshold_off"],
        ema_tau_s=settings["ema_tau_s"],
    )
    for host, feature, _ in trial["frames"]:
        detector.update(feature, host)
    return detector.get_window_result()


@pytest.mark.parametrize(
    "trial", [t for t in TRIALS if t["operator_action"] == "static"], ids=lambda t: t["phase"]
)
def test_confirmed_static_recordings_never_export_motion_interval(trial):
    result = replay(trial)
    assert not result.latched
    assert result.active_onset_host_mono_ns is None


def test_short_spike_and_ema_decay_are_not_sustained_motion():
    det = DtNormalizedMotionDetector()
    for i in range(50):
        det.update((0.1 if i >= 10 else 0, 0, 0), i * 33_333_333)
    result = det.get_window_result()
    assert not result.latched and result.active_onset_host_mono_ns is None
    assert result.uncertain


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_zero_mean_jitter_does_not_accumulate_as_motion(fps):
    det = DtNormalizedMotionDetector(threshold_on_m_s=0.067, threshold_off_m_s=0.036)
    for i in range(2 * fps):
        det.update((0.002 * (-1) ** i, 0, 0), round(i * 1e9 / fps))
    result = det.get_window_result()
    assert not result.latched and result.active_onset_host_mono_ns is None


def test_reversing_direction_does_not_prove_stillness():
    det = DtNormalizedMotionDetector(threshold_on_m_s=0.067, threshold_off_m_s=0.036)
    point = 0
    for i in range(180):
        speed = 0.08 if i < 90 else -0.08
        point += speed / 120
        det.update((point, 0, 0), round(i * 1e9 / 120))
    result = det.get_window_result()
    assert result.active_onset_host_mono_ns is not None
    assert not result.latched


def test_one_quiet_frame_is_not_a_confirmed_offset():
    det = DtNormalizedMotionDetector(ema_tau_s=0.001)
    point = 0
    for i in range(30):
        if i not in (20,):
            point += 0.01
        det.update((point, 0, 0), i * 33_333_333)
    assert not det.get_window_result().latched


@pytest.mark.parametrize("fps", [30, 60, 120])
def test_clean_motion_and_noisy_return_to_rest_still_detect(fps):
    det = DtNormalizedMotionDetector()
    for i in range(3 * fps):
        t = i / fps
        p = min(max(t - 0.5, 0), 0.5) * 0.5
        # Independent small alternating noise, below configured rest threshold.
        p += 0.00005 * np.sin(i * 1.7)
        det.update((p, 0, 0), round(t * 1e9))
    result = det.get_window_result()
    assert result.latched
    assert result.onset_host_mono_ns < result.offset_host_mono_ns


def state_machine():
    from emg_client.config.models import DiscreteCollectionConfig
    from emg_client.vision.discrete_gesture import DiscreteTrialPlan
    from emg_client.vision.gesture_state_machine import DiscreteGestureStateMachine

    cfg = DiscreteCollectionConfig(
        start_pause_sec=0.1, prepare_countdown_sec=0.1, action_window_sec=1, sub_mode="fixed_window"
    )
    sm = DiscreteGestureStateMachine(cfg, trial_plan=DiscreteTrialPlan.generate(cfg, num_trials=1))
    sm.start(1_000_000_000)
    sm.advance_time(1_100_000_000)
    sm.advance_time(1_200_000_000)
    return sm


def test_no_valid_observation_is_uncertain_not_static():
    sm = state_machine()
    for i in range(31):
        sm.update(None, 1_200_000_000 + round(i / 30 * 1e9))
    event = sm.events[0]
    assert event.detection_status == "uncertain"
    assert not event.should_write_csv_row()
    assert event.onset_host_mono_ns is None
    assert "无法确认" in sm.snapshot().prompt_subtitle


def test_unconfirmed_candidate_does_not_become_timeout_truncated():
    sm = state_machine()
    for i in range(30):
        sm.update((0, 0, 0), 1_200_000_000 + round(i / 30 * 1e9))
    # Single pulse immediately before the deadline has no continuous movement evidence.
    sm.update((0.2, 0, 0), 2_190_000_000)
    sm.advance_time(2_200_000_000)
    event = sm.events[0]
    assert event.detection_status == "uncertain"
    assert not event.should_write_csv_row()


def test_late_frame_cannot_create_movement_after_deadline_or_extend_window():
    sm = state_machine()
    for i in range(30):
        sm.update((0, 0, 0), 1_200_000_000 + round(i / 30 * 1e9))
    sm.update((1, 0, 0), 2_400_000_000)
    event = sm.events[0]
    assert event.detection_status == "timeout_no_motion"
    assert event.window_end_host_mono_ns == 2_200_000_000
    snapshot, sample, event = sm.update((0, 0, 0), 1_800_000_000)
    assert snapshot.t_host_mono_ns == 2_400_000_000
    assert sample is None and event is None


def test_unobserved_tail_cannot_be_reported_as_still_or_motion_to_deadline():
    sm = state_machine()
    for i in range(10):
        sm.update((i * 0.02, 0, 0), 1_200_000_000 + round(i / 30 * 1e9))
    sm.advance_time(2_800_000_000)
    event = sm.events[0]
    assert event.detection_status == "uncertain"
    assert not event.should_write_csv_row()


def test_uncertain_trial_roundtrips_and_is_saved_without_an_event_interval(tmp_path):
    from zipfile import ZipFile

    from emg_client.storage.bundle_writer import SessionBundleWriter
    from emg_client.vision.discrete_gesture import DiscreteGestureEvent

    sm = state_machine()
    for i in range(31):
        sm.update(None, 1_200_000_000 + round(i / 30 * 1e9))
    event = DiscreteGestureEvent.from_dict(sm.events[0].to_dict())
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="uncertain", mode="discrete")
    assert not writer.write_discrete_event(event)
    summary = writer.finalize()
    with ZipFile(summary.zip_path) as bundle:
        assert len(bundle.read("events.csv").splitlines()) == 1
        assert "uncertain" in bundle.read("events_timing.csv").decode()
    assert summary.quality["discrete_status_counts"] == {"uncertain": 1}


@pytest.mark.parametrize(
    "phase",
    [
        "product_fast_transition_whole_hand",
        "product_fixed_window_finger_wrist",
    ],
)
def test_clear_real_actions_are_preserved_alongside_static_rejection(phase):
    trial = next(
        t
        for t in TRIALS
        if t["run"].endswith("3a5800cd") and t["phase"] == phase and t["trial"] == 1
    )
    assert replay(trial).latched


def test_complete_action_survives_later_tracking_loss():
    det = DtNormalizedMotionDetector()
    for i in range(90):
        t = i / 30
        det.update((min(max(t - 0.5, 0), 0.5) * 0.5, 0, 0), round(t * 1e9))
    before = det.get_window_result()
    assert before.latched
    det.update(None, 4_000_000_000)
    after = det.get_window_result(5_000_000_000)
    assert after.latched and not after.uncertain
    assert after.onset_host_mono_ns == before.onset_host_mono_ns
    assert after.offset_host_mono_ns == before.offset_host_mono_ns


def test_missing_frame_interrupts_pending_stillness():
    det = DtNormalizedMotionDetector(ema_tau_s=0.001)
    for i in range(20):
        det.update((i * 0.01, 0, 0), i * 33_333_333)
    det.update((0.19, 0, 0), 666_666_660)  # only one quiet observation
    det.update(None, 699_999_993)
    det.update((0.19, 0, 0), 733_333_326)
    result = det.get_window_result()
    assert not result.latched and result.uncertain


def test_unobserved_prefix_cannot_be_labeled_no_motion():
    sm = state_machine()
    for i in range(7):
        sm.update((0, 0, 0), 2_000_000_000 + round(i / 30 * 1e9))
    assert sm.events[0].detection_status == "uncertain"
    assert not sm.events[0].should_write_csv_row()


def test_finished_short_candidate_is_rejected_not_unresolved():
    det = DtNormalizedMotionDetector(ema_tau_s=0.001)
    for i in range(60):
        det.update((0.1 if i >= 10 else 0, 0, 0), round(i / 30 * 1e9))
    result = det.get_window_result()
    assert not result.latched and result.active_onset_host_mono_ns is None
    assert result.unconfirmed_candidates == 1
    assert not result.uncertain
    assert result.rejected_transients == 1 and result.ambiguous_candidates == 0


def test_long_filtered_pulse_without_net_motion_remains_ambiguous():
    det = DtNormalizedMotionDetector()
    for i in range(60):
        det.update((0.1 if i >= 10 else 0, 0, 0), round(i / 30 * 1e9))
    result = det.get_window_result()
    assert result.uncertain and not result.latched
    assert result.ambiguous_candidates == 1
    assert result.rejected_transients == 0


def test_real_camera_motion_is_unchanged_and_resolved_transient_is_not_uncertain():
    trials = json.loads(
        gzip.decompress(
            (Path(__file__).parent / "fixtures/s015_camera_motion.json.gz").read_bytes()
        )
    )
    for trial in trials:
        event = trial["event"]
        settings = event["motion_diagnostics"]
        det = DtNormalizedMotionDetector(
            threshold_on_m_s=settings["threshold_on"],
            threshold_off_m_s=settings["threshold_off"],
            ema_tau_s=settings["ema_tau_s"],
            motion_mode=settings["motion_mode"],
        )
        for host, feature in trial["frames"]:
            det.update(feature, host)
        result = det.get_window_result(
            event["window_end_host_mono_ns"], window_start_ns=event["window_start_host_mono_ns"]
        )
        if event["trial_no"] == 1:
            assert result.latched
            assert result.onset_host_mono_ns == event["onset_host_mono_ns"]
            assert result.offset_host_mono_ns == event["offset_host_mono_ns"]
        else:
            assert not result.latched and not result.uncertain
            assert result.active_onset_host_mono_ns is None
            assert result.rejected_transients == 1
