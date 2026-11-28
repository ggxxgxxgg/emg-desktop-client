"""Final archive alignment must not depend on interleaved queue arrival order."""

from __future__ import annotations

import csv
import io
import json
from zipfile import ZipFile

import numpy as np
import pytest

from emg_client.emg.contracts import EmgBatch
from emg_client.storage.bundle_writer import SessionBundleWriter
from emg_client.vision.time_alignment import EmgTimeAnchorBuffer
from tests.test_s008_p4_storage_bundle_and_gc import _make_hand_frame


def batch(host, seconds, seq):
    return EmgBatch(
        source_kind="mock",
        device_id="AA:BB:CC:DD:EE:01",
        seq_start=seq,
        t_host_mono_ns=np.array([int(host * 1e9)], dtype=np.int64),
        t_device_s=np.array([seconds]),
        raw_uv=np.zeros((1, 16)),
    )


@pytest.mark.parametrize("interleaved", [False, True])
def test_late_right_anchor_cannot_leave_extrapolated_time_reversal(tmp_path, interleaved):
    writer = SessionBundleWriter(
        data_root_dir=tmp_path,
        session_id="test",
        mode="continuous",
        sample_rate_hz=2000,
        rate_hint_fps=30,
    )
    writer.write_emg_batch(batch(10, 100, 0))
    writer.write_emg_batch(batch(10.01, 100.05, 1))
    first = _make_hand_frame(1, 10_030_000_000, 0.03, base_val=0.1)
    second = _make_hand_frame(2, 10_050_000_000, 0.05, base_val=0.2)
    if interleaved:
        writer.write_hand_landmark_frame(first)  # old extrapolation:100.15
    writer.write_emg_batch(batch(10.04, 100.06, 2))
    if not interleaved:
        writer.write_hand_landmark_frame(first)
    writer.write_hand_landmark_frame(second)  # old extrapolation:100.063333 <100.15
    writer.write_emg_batch(batch(10.08, 100.10, 3))
    summary = writer.finalize()
    with ZipFile(summary.zip_path) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("hand_landmarks.csv").decode())))
        times = [float(row["timestamp"]) for row in rows]
        assert times == pytest.approx([100.056666667, 100.07], abs=1e-6)
        assert float(rows[0]["lm0_x"]) == pytest.approx(0.1)
        assert "vision_timing.csv" in z.namelist()
        timing = list(csv.DictReader(io.StringIO(z.read("vision_timing.csv").decode())))
        assert [int(r["host_mono_ns"]) for r in timing] == [10_030_000_000, 10_050_000_000]
        assert all(r["mapping"] == "bracket" for r in timing)
        assert not any(name.endswith(".sqlite3") for name in z.namelist())
    assert summary.quality["cross_stream_alignment"]["method"] == "finalized_emg_brackets"


def test_full_session_anchors_survive_small_preview_buffer_and_backfill(tmp_path):
    writer = SessionBundleWriter(
        data_root_dir=tmp_path,
        session_id="long",
        mode="continuous",
        sample_rate_hz=2000,
        rate_hint_fps=30,
        time_aligner=EmgTimeAnchorBuffer(max_anchors=2),
    )
    for seq in range(10):
        writer.write_emg_batch(batch(10 + seq, 100 + seq * 0.5, seq))
    writer.replace_hand_landmarks(
        [
            _make_hand_frame(2, 11_500_000_000, 1.5, base_val=0.2),
            _make_hand_frame(1, 10_500_000_000, 0.5, base_val=0.1),
        ]
    )
    result = writer.finalize()
    with ZipFile(result.zip_path) as z:
        rows = list(csv.DictReader(io.StringIO(z.read("hand_landmarks.csv").decode())))
        assert [float(r["timestamp"]) for r in rows] == [100.25, 100.75]
        assert [float(r["lm0_x"]) for r in rows] == pytest.approx([0.1, 0.2])
        quality = json.loads(z.read("quality.json"))
        assert quality["cross_stream_alignment"]["anchors"] == 10


def read_csv(bundle, name):
    return list(csv.DictReader(io.StringIO(bundle.read(name).decode())))


def test_discrete_endpoints_wait_for_final_anchors_and_preserve_empty_trials(tmp_path):
    from emg_client.vision.discrete_gesture import DiscreteGestureEvent

    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="events", mode="discrete")
    writer.write_emg_batch(batch(10, 100, 0))
    writer.write_emg_batch(batch(10.01, 100.05, 1))
    writer.write_discrete_event(
        DiscreteGestureEvent(
            start=0.03,
            end=0.05,
            name='动作,"一"\n下一行',
            trial_no=1,
            onset_host_mono_ns=10_030_000_000,
            offset_host_mono_ns=10_050_000_000,
        )
    )
    writer.write_discrete_event(
        DiscreteGestureEvent(
            start=0,
            end=0,
            name="静止",
            trial_no=2,
            detection_status="timeout_no_motion",
            window_start_host_mono_ns=10_060_000_000,
        )
    )
    writer.write_emg_batch(batch(10.04, 100.06, 2))
    writer.write_emg_batch(batch(10.08, 100.10, 3))
    result = writer.finalize()
    with ZipFile(result.zip_path) as bundle:
        events = read_csv(bundle, "events.csv")
        assert len(events) == 1
        assert events[0]["name"] == '动作,"一"\n下一行'
        assert float(events[0]["start"]) == pytest.approx(100.056667)
        assert float(events[0]["end"]) == pytest.approx(100.07)
        timing = read_csv(bundle, "events_timing.csv")
        assert len(timing) == 2 and timing[1]["row"] == ""
        assert timing[0]["start_mapping"] == timing[0]["end_mapping"] == "bracket"
        assert timing[1]["detection_status"] == "timeout_no_motion"
        assert json.loads(timing[0]["source_event"])["start"] == 0.03
    assert result.quality["cross_stream_alignment"]["valid"]
    from emg_client.acceptance.evidence import inspect_bundle

    assert inspect_bundle(tmp_path / "events.zip")["csv_rows"]["events.csv"] == 1


@pytest.mark.parametrize(
    "anchors,host,expected,mapping",
    [
        ([], 10, 0.25, "no_anchors"),
        ([(10, 100)], 10.5, 100.5, "single_anchor"),
        ([(10, 100), (12, 101)], 10, 100, "exact"),
        ([(10, 100), (12, 101)], 9, 99.5, "before_first"),
        ([(10, 100), (12, 101)], 13, 101.5, "after_last"),
        ([(10, 100), (12, 101)], 0, 0.25, "missing_host"),
    ],
)
def test_boundaries_and_fallback_are_explicit(tmp_path, anchors, host, expected, mapping):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="boundary")
    for seq, (h, seconds) in enumerate(anchors):
        writer.write_emg_batch(batch(h, seconds, seq))
    writer.write_hand_landmark_frame(_make_hand_frame(1, int(host * 1e9), 0.25))
    result = writer.finalize()
    with ZipFile(result.zip_path) as bundle:
        assert float(read_csv(bundle, "hand_landmarks.csv")[0]["timestamp"]) == expected
        assert read_csv(bundle, "vision_timing.csv")[0]["mapping"] == mapping
        assert not any("sqlite" in name or "journal" in name for name in bundle.namelist())
        assert set(bundle.namelist()) == {"manifest.json"} | {
            d["path"] for d in result.manifest["files"]
        }
    assert result.quality["cross_stream_alignment"]["valid"]


def test_duplicate_notification_host_uses_first_sample_even_across_batch_split(tmp_path):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="duplicate")
    writer.write_emg_batch(batch(10, 100, 0))
    writer.write_emg_batch(batch(10, 100.0045, 9))
    writer.write_emg_batch(batch(11, 101, 10))
    writer.write_hand_landmark_frame(_make_hand_frame(1, 10_000_000_000, 0))
    result = writer.finalize()
    with ZipFile(result.zip_path) as bundle:
        assert float(read_csv(bundle, "hand_landmarks.csv")[0]["timestamp"]) == 100
        assert read_csv(bundle, "alignment_anchors.csv")[0]["sample_seq"] == "0"


def test_disabling_backfill_alignment_is_preserved(tmp_path):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="disabled")
    writer.write_emg_batch(batch(10, 100, 0))
    writer.replace_hand_landmarks([_make_hand_frame(1, 10_000_000_000, 0.75)], align_to_emg=False)
    result = writer.finalize()
    with ZipFile(result.zip_path) as bundle:
        assert float(read_csv(bundle, "hand_landmarks.csv")[0]["timestamp"]) == 0.75
        assert read_csv(bundle, "vision_timing.csv")[0]["mapping"] == "disabled"


def test_invalid_anchors_are_reported_without_fabricating_times(tmp_path):
    from emg_client.acceptance.evidence import inspect_bundle

    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="regression")
    writer.write_emg_batch(batch(10, 100, 0))
    writer.write_emg_batch(batch(11, 99, 1))
    writer.write_hand_landmark_frame(_make_hand_frame(1, 10_000_000_000, 0))
    writer.write_hand_landmark_frame(_make_hand_frame(2, 11_000_000_000, 1))
    result = writer.finalize()
    alignment = result.quality["cross_stream_alignment"]
    assert not alignment["valid"]
    assert alignment["anchor_regressions"] == alignment["timestamp_regressions"] == 1
    with ZipFile(result.zip_path) as bundle:
        assert [float(r["timestamp"]) for r in read_csv(bundle, "hand_landmarks.csv")] == [100, 99]
    assert not inspect_bundle(tmp_path / "regression.zip")["checks"]["final_alignment_valid"]


@pytest.mark.parametrize("clean", [False, True])
def test_abort_releases_alignment_database(tmp_path, clean):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="abort")
    writer.write_emg_batch(batch(10, 100, 0))
    writer.write_hand_landmark_frame(_make_hand_frame(1, 10_000_000_000, 0))
    writer.abort(clean_partial=clean)
    assert not list(tmp_path.glob("*.zip"))
    if clean:
        assert not writer.partial_dir.exists()
    else:
        import sqlite3

        with sqlite3.connect(writer.partial_dir / "alignment.sqlite3", timeout=0) as db:
            assert db.execute("SELECT COUNT(*) FROM frames").fetchone()[0] == 1
            db.execute("BEGIN EXCLUSIVE")
            db.rollback()


def test_acceptance_catches_legacy_backward_and_nonfinite_visual_timestamps(tmp_path):
    from emg_client.acceptance.evidence import inspect_bundle

    path = tmp_path / "legacy.zip"
    with ZipFile(path, "w") as bundle:
        bundle.writestr("manifest.json", json.dumps({"mode": "continuous"}))
        bundle.writestr("quality.json", "{}")
        bundle.writestr("emg.csv", "timestamp,emg_ch0\n1,0\n2,0\n")
        bundle.writestr("emg_raw.csv", "timestamp,emg_ch0\n1,0\n2,0\n")
        bundle.writestr("hand_landmarks.csv", "timestamp,lm0_x\n1.8,0\n1.2,0\nnan,0\n")
    result = inspect_bundle(path)
    assert not result["checks"]["timestamps_valid"]
    assert result["timestamp_checks"]["hand_landmarks.csv"]["regressions"] == 1
    assert result["timestamp_checks"]["hand_landmarks.csv"]["nonfinite"] == 1
