"""Observable window semantics across warmup, wrap, migration and owned outputs."""
from __future__ import annotations

import numpy as np
import pytest

from emg_client.emg.stages import NormalizeStage, RectifyStage


def _stage(mode, window):
    if mode == 'rms':
        return RectifyStage(mode=mode, rms_window_ms=window)
    return NormalizeStage(mode=mode, zscore_window_ms=window)


def _reference(values, window, mode):
    result = np.empty_like(values)
    for i in range(len(values)):
        part = values[max(0, i-window+1):i+1].astype(np.longdouble)
        if mode == 'rms':
            result[i] = np.sqrt(np.mean(part * part, axis=0))
        else:
            part -= part[0].copy()
            mean = part.mean(axis=0)
            std = np.sqrt(((part - mean)**2).mean(axis=0))
            result[i] = (part[-1] - mean) / np.maximum(std, 1e-8)
    return result


@pytest.mark.parametrize('mode', ['rms', 'zscore'])
@pytest.mark.parametrize('window', [2, 3, 100, 101, 1000])
def test_readonly_strided_batches_keep_window_semantics_and_output_ownership(mode, window):
    rng = np.random.default_rng(52)
    # Different magnitudes per channel, sharp transitions and exact quiet intervals.
    data = rng.normal(size=(3 * window + 23, 32)) * np.linspace(1, 6000, 32)
    data[window:2 * window] = 0
    data[2 * window:] = 3210.123
    values = data[:, ::2]
    original = data.copy()
    values.setflags(write=False)
    stage = _stage(mode, window)
    outputs, snapshots = [], []
    offset = 0
    for size in [1, 10, window - 1, window, 2 * window]:
        block = values[offset:offset + size]
        output = stage.process_chunk(block)
        outputs.append(output)
        snapshots.append(output.copy())
        offset += len(block)
        empty = stage.process_chunk(values[:0])
        assert empty.shape == (0, 16)
    if offset < len(values):
        outputs.append(stage.process_chunk(values[offset:]))
        snapshots.append(outputs[-1].copy())
    stage.reset()
    stage.process_chunk(np.full((2 * window + 1, 16), 5000.0))
    for output, snapshot in zip(outputs, snapshots, strict=True):
        np.testing.assert_array_equal(output, snapshot)
    np.testing.assert_array_equal(data, original)
    np.testing.assert_allclose(np.concatenate(outputs), _reference(values, window, mode),
                               rtol=0, atol=1e-10)


@pytest.mark.parametrize('mode', ['rms', 'zscore'])
@pytest.mark.parametrize('prefix', [2, 99, 100, 101, 200])
def test_migration_at_warmup_and_ring_boundaries_rebuilds_only_retained_history(mode, prefix):
    values = np.random.default_rng(53).normal(0, 100, (prefix + 450, 16))
    source = _stage(mode, 100)
    source.process_chunk(values[:prefix])
    for new_window in [3, 99, 201]:
        target = _stage(mode, new_window)
        target.migrate_state_from(source)
        keep = min(new_window - 1, 99, prefix)
        expected = _reference(values[prefix-keep:], new_window, mode)[keep:]
        actual = np.concatenate([target.process_chunk(values[i:i+7])
                                 for i in range(prefix, len(values), 7)])
        np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-10)
