"""Byte-level fixtures distinguish interval reports and actual fresh ATT evidence."""

from __future__ import annotations

import struct
from datetime import UTC, datetime

import pytest

from emg_client.acceptance.gatt_trace import EPOCH_DELTA, extract_trace

TARGET = "FA:05:9D:5C:23:C4"
BASE = 1_798_000_000_000_000


def utc(seconds):
    return datetime.fromtimestamp(BASE / 1e6 + seconds, UTC).isoformat()


def trace(tmp_path, *, interval=12, response=True, fragmented=False, drops=0,
          repeat=False, other=False, cached=False, supervision=400):
    rows = []

    def add(kind, data, seconds, index=0):
        rows.append(struct.pack(">IIIIQ", len(data), len(data), index << 16 | kind,
                                drops, EPOCH_DELTA + BASE + int(seconds * 1e6)) + data)

    create = bytes.fromhex("0d2019600060000001c4235c9d05fa000c000c000000900100000000")
    add(2, create, 0)
    if repeat:
        add(2, create, 0.1)
    complete = b"\x3e\x13\x01\x00" + struct.pack("<H", 1536) + b"\x00\x01"
    complete += bytes.fromhex("c4235c9d05fa")
    complete += struct.pack("<HHH", interval, 0, supervision) + b"\x00"
    add(3, complete, 0.5)
    add(3, bytes.fromhex("3e060c0000060202"), 0.6)
    handle = 1537 if other else 1536

    def acl(kind, att, seconds):
        packet = struct.pack("<HH", len(att), 4) + att
        if fragmented and kind == 5:
            add(kind, struct.pack("<HH", handle | 0x2000, 5) + packet[:5], seconds)
            add(kind, struct.pack("<HH", handle | 0x1000, len(packet) - 5) + packet[5:],
                seconds + 0.001)
        else:
            add(kind, struct.pack("<HH", handle | 0x2000, len(packet)) + packet, seconds)
    if not cached:
        acl(4, b"\x0a\x12\x00", 14.1)
        if response:
            acl(5, b"\x0b\x58", 14.2)
    add(3, bytes.fromhex("050400000616"), 15)
    path = tmp_path / "trace.btsnoop"
    path.write_bytes(b"btsnoop\x00" + struct.pack(">II", 1, 2001) + b"".join(rows))
    return path


def probe():
    return {"hold_elapsed_seconds": 12, "read_started_utc": utc(14),
            "read_finished_utc": utc(14.3), "read": {"handle": 17, "value_hex": "58"}}


@pytest.mark.parametrize("interval", [12, 24, 36])
@pytest.mark.parametrize("fragmented", [False, True])
def test_decodes_request_complete_phy_and_matches_fresh_read(tmp_path, interval, fragmented):
    result = extract_trace(trace(tmp_path, interval=interval, fragmented=fragmented),
                           device_id=TARGET, adapter="hci0", probe=probe())
    assert result["classification"] == "target_trace_recorded"
    assert result["creates"][0]["intervals"][0]["min_ms"] == 15
    assert result["connections"][0]["interval_ms"] == interval * 1.25
    assert result["interval_within_request"] == (interval == 12)
    assert result["hold_supervision_windows"] == 3
    assert result["fresh_read_confirmed"]
    assert result["fresh_read_request"]["value_handle"] == 18  # not BlueZ declaration handle 17
    assert result["phy"][0]["rx_phy"] == 2
    assert result["disconnects"][0]["reason"] == 0x16


@pytest.mark.parametrize("kwargs", [{"response": False}, {"other": True}, {"cached": True}])
def test_never_calls_cached_or_other_handle_observations_fresh_read(tmp_path, kwargs):
    result = extract_trace(trace(tmp_path, **kwargs), device_id=TARGET,
                           adapter="hci0", probe=probe())
    assert not result["fresh_read_confirmed"]


@pytest.mark.parametrize("kind", ["truncated", "drops", "repeat", "wrong_controller", "early_end"])
def test_incomplete_capture_and_multiple_attempts_are_incomparable(tmp_path, kind):
    path = trace(tmp_path, drops=int(kind == "drops"), repeat=kind == "repeat")
    if kind == "truncated":
        path.write_bytes(path.read_bytes()[:-1])
    if kind == "early_end":
        path.write_bytes(path.read_bytes()[:-30])  # complete records, but cleanup not captured
    result = extract_trace(path, device_id=TARGET,
                           adapter="hci1" if kind == "wrong_controller" else "hci0", probe=probe())
    assert result["classification"] == "incomparable"
    assert result["issues"]


def test_longer_supervision_window_does_not_get_three_window_credit(tmp_path):
    result = extract_trace(trace(tmp_path, supervision=600), device_id=TARGET,
                           adapter="hci0", probe=probe())
    assert result["hold_supervision_windows"] == 2


def test_product_trace_limits_att_payloads_after_probe_but_still_checks_disconnect(tmp_path):
    path = trace(tmp_path)
    raw = path.read_bytes()
    packet = bytes.fromhex("00260a00060004001b2300010203")
    # Correct the ACL length to match the six-byte ATT payload plus L2CAP header.
    record = struct.pack(">IIIIQ", len(packet), len(packet), 5, 0,
                         EPOCH_DELTA + BASE + 14_500_000) + packet
    path.write_bytes(raw[:-30] + record + raw[-30:])
    result = extract_trace(path, device_id=TARGET, adapter="hci0", probe=probe(),
                           att_until_utc=utc(14.3))
    assert result["classification"] == "target_trace_recorded"
    assert result["later_att_messages_omitted"] == 1
    assert len(result["att"]) == 2 and result["fresh_read_confirmed"]
    assert result["disconnects"][0]["reason"] == 0x16
