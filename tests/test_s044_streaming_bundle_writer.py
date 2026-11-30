from __future__ import annotations

import hashlib
import io
import json
import os
import stat
import zipfile
from pathlib import Path

import numpy as np
import pytest

from emg_client.emg.contracts import EmgBatch
from emg_client.storage.bundle_writer import (
    EMG_CSV_COLUMNS,
    EMG_TIMING_COLUMNS,
    SessionBundleWriter,
)


def _legacy_waveform(timestamps, values):
    output = io.StringIO()
    output.write(",".join(EMG_CSV_COLUMNS) + "\n")
    np.savetxt(output, np.column_stack((timestamps, values)), fmt="%.6f", delimiter=",")
    return output.getvalue().replace("\n", os.linesep).encode()


@pytest.mark.parametrize("mode", ["continuous", "discrete"])
def test_chunked_writer_preserves_csv_bytes_and_verifies_all_members(tmp_path, monkeypatch, mode):
    writer = SessionBundleWriter(
        data_root_dir=tmp_path, session_id=mode, mode=mode, buffer_rows=269,
    )
    monkeypatch.setattr(zipfile, "ZIP64_LIMIT", 1024)
    raw_blocks, filtered_blocks, times = [], [], []
    timing = [",".join(EMG_TIMING_COLUMNS) + "\n"]
    start = 0
    batches = [(3, 0, "ms", False), (547, 1, "us", True), (29, 1, "us", False)]
    for count, epoch, unit, use_filter in batches:
        signal = np.arange(count * 32, dtype=np.float64) / 10000
        raw = signal.reshape(count, 32)[:, ::2]
        raw[0, :6] = [-0.0, -0.0000005, 0.0000015, float("nan"), float("inf"), 1.5e20]
        filtered = -raw if use_filter else None
        stream = (start + np.arange(count)) / 2000
        device = stream + 0.000000001
        host = 2**53 + start + np.arange(count, dtype=np.int64)
        tick = 2**53 + start + np.arange(count, dtype=np.int64) * 17
        seq = 2**53 + start
        batch = EmgBatch(
            "mock", "mock:00", seq, host, device, raw, filtered_uv=filtered,
            t_stream_s=stream, tick_raw=tick, clock_epoch_id=epoch, tick_unit=unit,
        )
        raw_blocks.append(raw)
        filtered_blocks.append(filtered if use_filter else raw)
        times.append(stream)
        for index in range(count):
            timing.append(
                f"{seq + index},{int(host[index])},{epoch},{int(tick[index])},{unit},"
                f"{device[index]:.9f},{stream[index]:.9f}\n"
            )
        assert writer.write_emg_batch(batch) == count
        start += count

    summary = writer.finalize()
    archive = Path(summary.zip_path).read_bytes()
    assert summary.zip_sha256 == hashlib.sha256(archive).hexdigest()
    assert summary.zip_size_bytes == len(archive)
    assert summary.emg_rows == summary.emg_raw_rows == start
    with zipfile.ZipFile(summary.zip_path) as bundle:
        assert bundle.testzip() is None
        manifest = json.loads(bundle.read("manifest.json"))
        assert manifest == summary.manifest
        assert set(bundle.namelist()) == {item["path"] for item in manifest["files"]} | {
            "manifest.json"
        }
        for descriptor in manifest["files"]:
            payload = bundle.read(descriptor["path"])
            assert descriptor["size_bytes"] == len(payload)
            assert descriptor["sha256"] == hashlib.sha256(payload).hexdigest()
        timestamps = np.concatenate(times)
        assert bundle.read("emg.csv") == _legacy_waveform(
            timestamps, np.concatenate(filtered_blocks),
        )
        assert bundle.read("emg_raw.csv") == _legacy_waveform(
            timestamps, np.concatenate(raw_blocks),
        )
        assert bundle.read("emg_timing.csv") == "".join(timing).replace("\n", os.linesep).encode()
        assert all(not info.flag_bits & 0x08 for info in bundle.infolist())


def test_archive_sync_failure_never_publishes_and_retains_readable_rows(tmp_path, monkeypatch):
    writer = SessionBundleWriter(data_root_dir=tmp_path, session_id="failed-zip", buffer_rows=5)
    samples = np.arange(7, dtype=np.float64)
    writer.write_emg_batch(EmgBatch(
        "mock", "mock:00", 0, 1_000_000 + samples.astype(np.int64), samples,
        np.repeat(samples[:, None], 16, axis=1),
    ))
    synced = []

    def fail_zip_sync(fd):
        assert stat.S_ISREG(os.fstat(fd).st_mode)
        assert not writer.final_zip_path.exists()
        synced.append(fd)
        raise OSError("archive sync failed")

    with monkeypatch.context() as patch:
        patch.setattr(os, "fsync", fail_zip_sync)
        with pytest.raises(OSError, match="archive sync failed"):
            writer.finalize()
    assert len(synced) == 1
    assert not writer.final_zip_path.exists()
    assert not writer.is_finalized

    recovery = writer.preserve_partial()
    for name in ("emg.csv", "emg_raw.csv", "emg_timing.csv"):
        assert len((recovery / name).read_text().splitlines()) == 8

    # The same inputs can finish through the normal path after the storage failure clears.
    summary = writer.finalize()
    assert summary.emg_rows == summary.emg_raw_rows == 7
    with zipfile.ZipFile(summary.zip_path) as bundle:
        assert bundle.testzip() is None


@pytest.mark.parametrize("during_ingest", [False, True])
def test_csv_block_failure_preserves_complete_rows(tmp_path, monkeypatch, during_ingest):
    buffer_rows = 300 if during_ingest else 800
    writer = SessionBundleWriter(
        data_root_dir=tmp_path, session_id="failed-block", buffer_rows=buffer_rows,
    )
    writer.start()
    start = 300 if during_ingest else 0
    if during_ingest:
        prefix = np.arange(start, dtype=np.float64)
        writer.write_emg_batch(EmgBatch(
            "mock", "mock:00", 0, 1_000_000 + prefix.astype(np.int64), prefix,
            np.repeat(prefix[:, None], 16, axis=1),
        ))
    samples = np.arange(600, dtype=np.float64)
    batch = EmgBatch(
        "mock", "mock:00", start, 1_000_000 + start + samples.astype(np.int64), samples + start,
        np.repeat(samples[:, None], 16, axis=1),
    )
    if not during_ingest:
        writer.write_emg_batch(batch)
    raw = writer._emg_raw_fh
    write_raw = raw.write
    writes = 0

    def fail_second_block(block):
        nonlocal writes
        writes += 1
        if writes == 2:
            raise OSError("second raw block failed")
        return write_raw(block)

    with monkeypatch.context() as patch:
        patch.setattr(raw, "write", fail_second_block)
        with pytest.raises(OSError, match="second raw block failed"):
            if during_ingest:
                writer.write_emg_batch(batch)
            else:
                writer.finalize()
    assert not writer.final_zip_path.exists()

    names = ("emg.csv", "emg_raw.csv", "emg_timing.csv")
    if during_ingest:
        with pytest.raises(OSError, match="requires session recovery"):
            writer.finalize()
        recovery = writer.preserve_partial()
        for name in names:
            assert len((recovery / name).read_text().splitlines()) == 301, name
        return

    summary = writer.finalize()
    with zipfile.ZipFile(summary.zip_path) as bundle:
        for name in names:
            assert len(bundle.read(name).splitlines()) == 601, name
