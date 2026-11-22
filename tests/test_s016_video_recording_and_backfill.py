"""Unit, stress, and MediaPipe integration tests for S016: 30-120Hz video & offline backfill."""

from __future__ import annotations

import queue
import tracemalloc
from pathlib import Path
from typing import Any

from emg_client.config.models import AppConfig, VisionConfig
from emg_client.contracts.ipc import (
    ControlCommand,
    ControlCommandType,
    ProcessRole,
    StatusEventType,
)
from emg_client.processes.p3_vision import P3VisionRuntime
from emg_client.vision import (
    HAND_LANDMARK_CSV_COLUMNS,
    FrameTimestampRecord,
    MediaPipeTasksBackend,
    OfflineLandmarkBackfiller,
    SimulatedDetectorBackend,
    StreamingVideoRecorder,
    SyntheticCameraSource,
    load_frame_timestamp_records,
)


def test_p3_vision_record_raw_video_disabled_creates_no_video_files(tmp_path: Path) -> None:
    shm_name = "emg_test_s016_disabled_shm"
    cfg = AppConfig(
        vision=VisionConfig(
            source_kind="synthetic",
            camera_id="cam0",
            width=320,
            height=240,
            target_fps=60,
            shm_preview_name=shm_name,
            record_raw_video=False,
            offline_full_frame_backfill=True,
        ),
        data_root_dir=str(tmp_path / "sessions"),
    )
    cmd_q: queue.Queue[Any] = queue.Queue()
    status_q: queue.Queue[Any] = queue.Queue()
    source = SyntheticCameraSource(
        camera_id="cam0",
        width=320,
        height=240,
        target_fps=60.0,
        realtime_pacing=False,
    )
    backend = SimulatedDetectorBackend()

    runtime = P3VisionRuntime(
        config=cfg,
        cmd_queue=cmd_q,
        status_queue=status_q,
        source=source,
        detector_backend=backend,
        shm_preview_name=shm_name,
        enable_shm_preview=False,
        async_inference=False,
    )
    try:
        runtime.handle_command(
            ControlCommand(
                command_id="cmd-start-no-video",
                command_type=ControlCommandType.START_SESSION,
                target_role=ProcessRole.P3_VISION,
                payload={"session_id": "sess-no-video"},
            )
        )
        assert runtime.video_recorder is None

        for _ in range(30):
            pkt = runtime.capture_and_dispatch_once()
            assert pkt is not None

        runtime.handle_command(
            ControlCommand(
                command_id="cmd-stop-no-video",
                command_type=ControlCommandType.STOP_SESSION,
                target_role=ProcessRole.P3_VISION,
            )
        )
        assert runtime.last_recording_summary is None
        assert runtime.last_backfill_summary is None
        assert not (tmp_path / "sessions" / "videos").exists()
    finally:
        runtime.close_resources()


def test_streaming_video_recorder_partial_staging_atomic_finalize_and_conservation(
    tmp_path: Path,
) -> None:
    data_root = tmp_path / "data_root"
    recorder = StreamingVideoRecorder(
        data_root_dir=data_root,
        session_id="sess-rec-001",
        camera_id="cam0",
        width=320,
        height=240,
        target_fps=60.0,
        queue_capacity=32,
    )
    source = SyntheticCameraSource(
        camera_id="cam0",
        width=320,
        height=240,
        target_fps=60.0,
        realtime_pacing=False,
        no_hand_every_n=4,
    )
    source.start_session()
    recorder.start()

    try:
        # While recording is active, .partial staging directory must exist and final dir must not
        assert recorder.is_recording is True
        assert recorder.partial_dir.is_dir()
        assert not recorder.final_dir.exists()

        captured_packets = []
        for _ in range(80):
            pkt = source.read_frame()
            assert pkt is not None
            ok = recorder.submit_frame(pkt)
            assert ok is True
            captured_packets.append(pkt)

        summary = recorder.stop_and_finalize()
        assert summary.finalized is True
        assert summary.partial_cleaned is True
        assert not recorder.partial_dir.exists()
        assert recorder.final_dir.is_dir()

        # Verify zero frame loss conservation
        assert summary.submitted_frames == 80
        assert summary.written_frames == 80
        assert summary.dropped_frames == 0
        assert summary.write_errors == 0
        assert summary.bytes_written > 0
        assert summary.codec_fourcc == "MJPG"
        assert summary.container_ext == ".avi"

        assert summary.video_path is not None
        assert summary.frames_csv_path is not None
        video_file = Path(summary.video_path)
        csv_file = Path(summary.frames_csv_path)
        assert video_file == data_root / "videos" / "sess-rec-001" / "cam0_raw.avi"
        assert csv_file == data_root / "videos" / "sess-rec-001" / "cam0_frames.csv"
        assert video_file.is_file()
        assert csv_file.is_file()

        # Verify no .partial files remain inside finalized directory
        leftover_partials = list(recorder.final_dir.glob("*.partial*"))
        assert leftover_partials == []

        # Verify frame index CSV timestamps match original host monotonic timestamps 100%
        records = load_frame_timestamp_records(csv_file)
        assert len(records) == 80
        for pkt, rec in zip(captured_packets, records, strict=True):
            assert rec.seq_num == pkt.seq_num
            assert rec.camera_id == "cam0"
            assert rec.t_host_mono_ns == pkt.t_host_mono_ns
            assert rec.timestamp_s == pkt.timestamp_s
            assert rec.width == 320
            assert rec.height == 240
            assert rec.synthetic_hand_present == pkt.synthetic_hand_present
    finally:
        recorder.close()
        source.close()


def test_streaming_video_recorder_codec_fallback_and_rawframes_backfill(
    tmp_path: Path,
) -> None:
    """Verify fallback when OpenCV VideoWriter fails to open MJPG/mp4v codecs."""

    class _ClosedWriterStub:
        def isOpened(self) -> bool:
            return False

        def release(self) -> None:
            pass

    recorder = StreamingVideoRecorder(
        data_root_dir=tmp_path / "fallback_root",
        session_id="sess-fallback",
        camera_id="cam0",
        width=160,
        height=120,
        target_fps=60.0,
        queue_capacity=16,
        video_writer_factory=lambda *_args: _ClosedWriterStub(),
    )
    source = SyntheticCameraSource(
        camera_id="cam0",
        width=160,
        height=120,
        target_fps=60.0,
        realtime_pacing=False,
        no_hand_every_n=3,
    )
    source.start_session()
    recorder.start()
    try:
        for _ in range(15):
            pkt = source.read_frame()
            assert pkt is not None
            assert recorder.submit_frame(pkt) is True

        rec_summary = recorder.stop_and_finalize()
        assert rec_summary.codec_fourcc == "RAW_RGB"
        assert rec_summary.container_ext == ".rawframes"
        assert rec_summary.written_frames == 15
        assert rec_summary.dropped_frames == 0

        backfiller = OfflineLandmarkBackfiller(
            detector_backend=SimulatedDetectorBackend(),
        )
        bf_summary, frames = backfiller.backfill_from_recording_summary(rec_summary)
        assert bf_summary.completed is True
        assert bf_summary.total_video_frames == 15
        assert bf_summary.inferred_frames == 15
        assert bf_summary.tracked_hand_frames == 10
        assert bf_summary.no_hand_frames == 5
        assert bf_summary.csv_rows_written == 10
        assert len(frames) == 15
    finally:
        recorder.close()
        source.close()


def test_120hz_live_spike_skips_recovered_by_offline_full_frame_backfill(
    tmp_path: Path,
) -> None:
    """Verify frames skipped during 120Hz live capture are 100% recovered offline."""
    data_root = tmp_path / "sessions"
    cfg = AppConfig(
        vision=VisionConfig(
            source_kind="synthetic",
            camera_id="cam0",
            width=320,
            height=240,
            target_fps=120,
            shm_preview_name="emg_test_s016_120hz_backfill_shm",
            record_raw_video=True,
            offline_full_frame_backfill=True,
        ),
        data_root_dir=str(data_root),
    )
    cmd_q: queue.Queue[Any] = queue.Queue()
    status_q: queue.Queue[Any] = queue.Queue()
    vision_data_q: queue.Queue[Any] = queue.Queue(maxsize=512)

    # Every 5th frame has no hand; live detector simulates 100ms CPU spike on no-hand frames
    source = SyntheticCameraSource(
        camera_id="cam0",
        width=320,
        height=240,
        target_fps=120.0,
        realtime_pacing=False,
        no_hand_every_n=5,
    )
    live_backend = SimulatedDetectorBackend(
        tracked_delay_ms=8.0,
        no_hand_spike_delay_ms=90.0,
    )
    offline_backend = SimulatedDetectorBackend(
        tracked_delay_ms=0.0,
        no_hand_spike_delay_ms=0.0,
    )

    runtime = P3VisionRuntime(
        config=cfg,
        cmd_queue=cmd_q,
        status_queue=status_q,
        vision_data_queue=vision_data_q,
        source=source,
        detector_backend=live_backend,
        offline_backfill_backend=offline_backend,
        enable_shm_preview=False,
        async_inference=True,
        recorder_queue_capacity=64,
    )

    total_frames = 60
    captured_packets = []
    try:
        runtime.handle_command(
            ControlCommand(
                command_id="cmd-start-120hz",
                command_type=ControlCommandType.START_SESSION,
                target_role=ProcessRole.P3_VISION,
                payload={"session_id": "sess-120hz-spike"},
            )
        )
        assert runtime.video_recorder is not None
        assert runtime.video_recorder.is_recording is True

        for _ in range(total_frames):
            pkt = runtime.capture_and_dispatch_once()
            assert pkt is not None
            captured_packets.append(pkt)

        # Live runner is busy on 90ms spike frames, so it must have skipped frames
        assert runtime.runner.skipped_busy_frames > 0
        assert runtime.runner.inferred_frames < total_frames

        # Stop session -> finalizes video and runs offline full-frame backfill automatically
        runtime.handle_command(
            ControlCommand(
                command_id="cmd-stop-120hz",
                command_type=ControlCommandType.STOP_SESSION,
                target_role=ProcessRole.P3_VISION,
            )
        )

        rec_summary = runtime.last_recording_summary
        bf_summary = runtime.last_backfill_summary
        assert rec_summary is not None
        assert bf_summary is not None

        # 1. Video recorder wrote 100% of the 60 frames with 0 drops
        assert rec_summary.submitted_frames == total_frames
        assert rec_summary.written_frames == total_frames
        assert rec_summary.dropped_frames == 0
        assert rec_summary.write_errors == 0
        assert rec_summary.finalized is True
        assert rec_summary.partial_cleaned is True

        # 2. Offline backfill inferred 100% of the 60 frames (48 tracked + 12 no-hand)
        expected_no_hand = total_frames // 5
        expected_tracked = total_frames - expected_no_hand
        assert bf_summary.total_video_frames == total_frames
        assert bf_summary.inferred_frames == total_frames
        assert bf_summary.tracked_hand_frames == expected_tracked
        assert bf_summary.no_hand_frames == expected_no_hand
        assert bf_summary.csv_rows_written == expected_tracked

        # 3. Verify every backfilled frame's timestamp matches original capture monotonic clock
        backfilled_frames = runtime.last_backfilled_frames
        assert len(backfilled_frames) == total_frames
        for orig_pkt, bf_frame in zip(captured_packets, backfilled_frames, strict=True):
            assert bf_frame.seq_num == orig_pkt.seq_num
            assert bf_frame.t_host_mono_ns == orig_pkt.t_host_mono_ns
            assert bf_frame.timestamp_s == orig_pkt.timestamp_s
            expected_has_hand = (orig_pkt.seq_num % 5) != 0
            assert bf_frame.hand_detected is expected_has_hand

        # 4. Verify output hand_landmarks.csv skips no-hand frames and preserves exact timestamps
        assert bf_summary.output_csv_path is not None
        csv_path = Path(bf_summary.output_csv_path)
        assert csv_path.is_file()
        lines = [
            line.strip()
            for line in csv_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        assert lines[0] == ",".join(HAND_LANDMARK_CSV_COLUMNS)
        assert len(lines) == 1 + expected_tracked

        expected_tracked_timestamps = [
            f"{pkt.timestamp_s:.6f}"
            for pkt in captured_packets
            if (pkt.seq_num % 5) != 0
        ]
        actual_csv_timestamps = [line.split(",")[0] for line in lines[1:]]
        assert actual_csv_timestamps == expected_tracked_timestamps

        # 5. Verify telemetry payload in SESSION_STOPPED status event contains recording & backfill
        events = []
        while not status_q.empty():
            events.append(status_q.get_nowait())
        stopped_events = [e for e in events if e.event_type == StatusEventType.SESSION_STOPPED]
        assert len(stopped_events) == 1
        payload = stopped_events[0].payload
        assert payload["video_recording_enabled"] is True
        assert payload["offline_backfill_enabled"] is True
        assert payload["video_recording"]["written_frames"] == total_frames
        assert payload["video_recording"]["dropped_frames"] == 0
        assert payload["offline_backfill"]["inferred_frames"] == total_frames
        assert payload["offline_backfill"]["tracked_hand_frames"] == expected_tracked
        assert payload["diagnostics"]["video_written_frames"] == total_frames
        assert payload["diagnostics"]["offline_backfilled_frames"] == total_frames
        assert payload["diagnostics"]["offline_backfilled_tracked_frames"] == expected_tracked
    finally:
        runtime.close_resources()


def test_60hz_and_120hz_streaming_recording_constant_memory_and_zero_drops(
    tmp_path: Path,
) -> None:
    """Verify 60Hz/120Hz streaming recording has 0 dropped frames and flat memory (<10 MiB)."""
    for target_fps, num_frames in ((60.0, 360), (120.0, 720)):
        session_id = f"sess-mem-{int(target_fps)}hz"
        source = SyntheticCameraSource(
            camera_id="cam0",
            width=640,
            height=480,
            target_fps=target_fps,
            realtime_pacing=False,
        )
        recorder = StreamingVideoRecorder(
            data_root_dir=tmp_path / "mem_test_root",
            session_id=session_id,
            camera_id="cam0",
            width=640,
            height=480,
            target_fps=target_fps,
            queue_capacity=32,
            block_timeout_s=1.0,
        )
        source.start_session()
        recorder.start()

        try:
            # Warm up 32 frames to populate pre-allocated ring slots
            for _ in range(32):
                pkt = source.read_frame()
                assert pkt is not None
                assert recorder.submit_frame(pkt) is True

            tracemalloc.start()
            base_curr, _ = tracemalloc.get_traced_memory()

            for _ in range(num_frames):
                pkt = source.read_frame()
                assert pkt is not None
                assert recorder.submit_frame(pkt) is True

            summary = recorder.stop_and_finalize()
            _, peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

            growth_mib = max(0, peak_bytes - base_curr) / (1024.0 * 1024.0)
            assert growth_mib < 10.0, (
                f"StreamingVideoRecorder memory grew by {growth_mib:.2f} MiB at {target_fps}Hz"
            )
            assert summary.submitted_frames == num_frames + 32
            assert summary.written_frames == num_frames + 32
            assert summary.dropped_frames == 0
            assert summary.write_errors == 0
            assert summary.finalized is True
            assert summary.partial_cleaned is True
        finally:
            if tracemalloc.is_tracing():
                tracemalloc.stop()
            recorder.close()
            source.close()


def test_real_mediapipe_tasks_backend_offline_backfill_end_to_end(tmp_path: Path) -> None:
    """Verify real MediaPipeTasksBackend resets temporal state and backfills AVI video."""
    recorder = StreamingVideoRecorder(
        data_root_dir=tmp_path / "real_mp_root",
        session_id="sess-real-mp",
        camera_id="cam0",
        width=320,
        height=240,
        target_fps=30.0,
        queue_capacity=16,
    )
    source = SyntheticCameraSource(
        camera_id="cam0",
        width=320,
        height=240,
        target_fps=30.0,
        realtime_pacing=False,
    )
    backend = MediaPipeTasksBackend(
        verify_model_sha256=True,
        accelerator_preference="cpu",
        mediapipe_workers=2,
    )
    source.start_session()
    recorder.start()
    try:
        packets = []
        for _ in range(6):
            pkt = source.read_frame()
            assert pkt is not None
            assert recorder.submit_frame(pkt) is True
            packets.append(pkt)

        # Simulate live inference advancing backend timestamp to last frame first
        backend.detect(packets[-1], int(packets[-1].t_host_mono_ns // 1_000_000))

        rec_summary = recorder.stop_and_finalize()
        assert rec_summary.written_frames == 6
        assert rec_summary.dropped_frames == 0

        backfiller = OfflineLandmarkBackfiller(
            detector_backend=backend,
            reset_backend_before_run=True,
        )
        bf_summary, frames = backfiller.backfill_from_recording_summary(rec_summary)
        assert bf_summary.completed is True
        assert bf_summary.total_video_frames == 6
        assert bf_summary.inferred_frames == 6
        assert bf_summary.active_delegate == "cpu"
        assert len(frames) == 6
        for orig_pkt, bf_frame in zip(packets, frames, strict=True):
            assert bf_frame.seq_num == orig_pkt.seq_num
            assert bf_frame.t_host_mono_ns == orig_pkt.t_host_mono_ns
            assert bf_frame.timestamp_s == orig_pkt.timestamp_s
            assert isinstance(bf_frame.hand_detected, bool)
    finally:
        recorder.close()
        source.close()
        backend.close()


def test_frame_timestamp_record_roundtrip_and_minimal_four_column_parsing() -> None:
    rec = FrameTimestampRecord(
        seq_num=42,
        camera_id="cam0",
        t_host_mono_ns=123456789012345,
        timestamp_s=123456.789012345,
        width=1920,
        height=1080,
        synthetic_hand_present=False,
    )
    row = rec.to_csv_row()
    parsed = FrameTimestampRecord.from_csv_row(row)
    assert parsed == rec
    assert parsed.to_dict()["seq_num"] == 42

    # Minimal 4-column legacy/external row
    minimal = FrameTimestampRecord.from_csv_row("7,cam0,987654321000,987.654321")
    assert minimal.seq_num == 7
    assert minimal.camera_id == "cam0"
    assert minimal.t_host_mono_ns == 987654321000
    assert minimal.timestamp_s == 987.654321
    assert minimal.synthetic_hand_present is None
