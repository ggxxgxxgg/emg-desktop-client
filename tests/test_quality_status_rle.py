"""Lossless quality sidecar validation and objective status counting."""

from io import StringIO

import numpy as np
import pytest

from emg_client.emg.quality_status import (
    BIT_AFTER_EPOCH_BREAK,
    BIT_DIRECT_INTERPOLATED,
    BIT_DROPOUT_FILL,
    BIT_FILTER_WARMUP,
    BIT_RATE_DEGRADED,
    STATUS_RLE_COLUMNS,
    ResamplingQualityAccumulator,
    RleStatusWriter,
    decode_rle_status,
)

_HEADER = ",".join(STATUS_RLE_COLUMNS) + "\n"


def test_streaming_rle_round_trips_all_masks_and_never_merges_epochs() -> None:
    stream = StringIO()
    writer = RleStatusWriter(stream)
    all_masks = np.arange(128, dtype=np.uint8)
    writer.append(np.array([0, 0], dtype=np.uint8), 0)
    writer.append(all_masks, 0)
    writer.append(np.array([127], dtype=np.uint8), 0)
    writer.append(np.array([127, 127], dtype=np.uint8), 2)
    writer.finish()
    writer.finish()
    assert writer.sample_count == 133
    assert writer.run_count == 129
    assert stream.getvalue().splitlines()[1] == "0,3,0,0"
    assert stream.getvalue().splitlines()[-2:] == ["129,2,127,0", "131,2,127,2"]
    stream.seek(0)
    decoded = decode_rle_status(stream, 133)
    assert decoded.dtype == np.uint8
    assert decoded.tobytes() == bytes([0, 0, *range(128), 127, 127, 127])
    with pytest.raises(ValueError, match="finished"):
        writer.append(all_masks, 2)


@pytest.mark.parametrize("invalid", [
    "", "1,2,0,0\n", "0,1,0,0\n", "0,3,0,0\n", "0,0,0,0\n", "0,2,128,0\n",
    "0,2,0,-1\n", "0,2,0,0,0\n", "0,1,0,0\n0,1,0,0\n", '0,2,"0,0\n',
])
def test_decoder_rejects_malformed_or_misaligned_runs(invalid: str) -> None:
    with pytest.raises(ValueError):
        decode_rle_status(StringIO(_HEADER + invalid), 2)


def test_empty_sidecar_and_writer_rejects_reserved_bit() -> None:
    stream = StringIO()
    writer = RleStatusWriter(stream)
    with pytest.raises(ValueError, match="127"):
        writer.append(np.array([0, 128], dtype=np.uint8), 0)
    writer.finish()
    assert writer.sample_count == 0
    assert decode_rle_status(StringIO(stream.getvalue()), 0).size == 0


def test_accumulator_counts_overlapping_bits_and_physical_gap_classes() -> None:
    quality = ResamplingQualityAccumulator()
    quality.observe_status(np.array([
        0, BIT_DIRECT_INTERPOLATED | BIT_RATE_DEGRADED, BIT_DROPOUT_FILL,
        BIT_FILTER_WARMUP | BIT_AFTER_EPOCH_BREAK,
    ], dtype=np.uint8))
    for missing_ms, dropout in ((5, False), (20, True), (100, True), (101, True)):
        quality.observe_gap(missing_ms, dropout=dropout)
    stats = quality.snapshot()
    assert stats["standardized_samples_written"] == 4
    assert stats["max_single_gap_ms"] == 101
    assert stats["dropout_interval_count"] == 3
    assert list(stats["raw_gap_buckets_ms"].values()) == [1, 1, 1, 1]
    counts, ratios = stats["sample_status_counts"], stats["sample_status_ratios"]
    assert counts["native_clean"] == counts["direct_interpolated"] == counts["rate_degraded"] == 1
    assert counts["fir_interp_influenced"] == counts["iir_interp_influenced"] == 0
    assert ratios["dropout_fill"] == ratios["filter_warmup"] == ratios["after_epoch_break"] == 0.25
