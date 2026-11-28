"""Conservative offline extraction from Linux monitor btsnoop, never a radio operation."""

from __future__ import annotations

import hashlib
import struct
from datetime import UTC, datetime
from pathlib import Path

EPOCH_DELTA = 0x00DCDDB30F2F8000


def u16(data, offset):
    return struct.unpack_from("<H", data, offset)[0]


def address(data):
    return ":".join(f"{byte:02X}" for byte in data[::-1])


def read_records(path):
    data = path.read_bytes()
    if data[:16] != b"btsnoop\x00" + struct.pack(">II", 1, 2001):
        raise ValueError("Expected Linux monitor btsnoop v1/datalink 2001")
    offset, records = 16, []
    while offset < len(data):
        if len(data) - offset < 24:
            raise ValueError("Truncated btsnoop record header")
        original, included, flags, drops, timestamp = struct.unpack_from(">IIIIQ", data, offset)
        if original != included or offset + 24 + included > len(data):
            raise ValueError("Truncated btsnoop payload")
        payload = data[offset + 24:offset + 24 + included]
        records.append({"record": len(records) + 1, "file_offset": offset,
                        "index": flags >> 16, "kind": flags & 0xffff, "drops": drops,
                        "unix_us": timestamp - EPOCH_DELTA, "data": payload})
        offset += 24 + included
    return records, {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def anchor(row):
    return {key: row[key] for key in ("record", "file_offset", "index", "unix_us")} | {
        "utc": datetime.fromtimestamp(row["unix_us"] / 1e6, UTC).isoformat(),
        "hex": row["data"].hex(),
    }


def extract_trace(
    path: Path, *, device_id: str, adapter: str, probe: dict, att_until_utc: str | None = None,
) -> dict:
    cutoff = datetime.fromisoformat(att_until_utc).timestamp() * 1e6 if att_until_utc else None
    result = {"classification": "incomparable", "issues": [], "creates": [],
              "connections": [], "phy": [], "updates": [], "disconnects": [],
              "att": [], "parameter_commands": [], "other_connection_events": 0,
              "scope": "Host HCI reports; not air-interface parameters or hardware causation"}
    if cutoff is not None:
        result.update(att_until_utc=att_until_utc, later_att_messages_omitted=0)
    try:
        records, result["input"] = read_records(path)
        selected = [row for row in records if row["index"] == int(adapter[3:])]
        result["max_reported_drops"] = max((row["drops"] for row in records), default=0)
        if result["max_reported_drops"]:
            result["issues"].append("capture_reported_drops")
        target = device_id.upper()
        active_handle = None
        fragments = {}
        for row in selected:
            b, kind = row["data"], row["kind"]
            if kind == 2:
                if len(b) < 3 or len(b) != 3 + b[2]:
                    raise ValueError("Malformed HCI command")
                op, p = u16(b, 0), b[3:]
                if op in (0x200d, 0x2043):
                    if len(p) < (25 if op == 0x200d else 10):
                        raise ValueError("Short Create Connection")
                    peer = address(p[6:12] if op == 0x200d else p[3:9])
                    if peer != target:
                        continue
                    intervals = []
                    offsets = [13] if op == 0x200d else [
                        14 + i * 16 for i in range(p[9].bit_count())]
                    for offset in offsets:
                        intervals.append({"min_ms": u16(p, offset) * 1.25,
                                          "max_ms": u16(p, offset + 2) * 1.25,
                                          "supervision_ms": u16(p, offset + 6) * 10})
                    result["creates"].append(anchor(row) | {
                        "opcode": op, "peer": peer, "intervals": intervals})
                elif op in (0x2013, 0x2020, 0x2021, 0x2031, 0x2032, 0x0406):
                    if active_handle is not None and u16(p, 0) == active_handle:
                        result["parameter_commands"].append(anchor(row) | {"opcode": op})
            elif kind == 3:
                if len(b) < 2 or len(b) != 2 + b[1]:
                    raise ValueError("Malformed HCI event")
                if b[0] == 0x3e and len(b) >= 3:
                    sub = b[2]
                    if sub in (1, 10):
                        offset = 14 if sub == 1 else 26
                        if len(b) < offset + 7:
                            raise ValueError("Short LE Connection Complete")
                        if address(b[8:14]) != target:
                            result["other_connection_events"] += 1
                            continue
                        active_handle = u16(b, 4) if b[3] == 0 else None
                        result["connections"].append(anchor(row) | {
                            "status": b[3], "handle": active_handle, "role": b[6],
                            "interval_ms": u16(b, offset) * 1.25,
                            "supervision_ms": u16(b, offset + 4) * 10})
                    elif sub in (3, 6, 12) and active_handle is not None:
                        handle_offset = 3 if sub == 6 else 4
                        if u16(b, handle_offset) != active_handle:
                            continue
                        item = anchor(row) | {"handle": active_handle, "subevent": sub}
                        if sub == 3:
                            item.update(status=b[3], interval_ms=u16(b, 6) * 1.25,
                                        supervision_ms=u16(b, 10) * 10)
                        elif sub == 12:
                            item.update(status=b[3], tx_phy=b[6], rx_phy=b[7])
                        result["phy" if sub == 12 else "updates"].append(item)
                elif b[0] == 5 and len(b) >= 6 and active_handle is not None:
                    if u16(b, 3) == active_handle:
                        result["disconnects"].append(anchor(row) | {
                            "handle": active_handle, "reason": b[5], "status": b[2]})
                        active_handle = None
                        fragments.clear()
            elif kind in (4, 5) and active_handle is not None:
                if len(b) < 4 or len(b) != 4 + u16(b, 2):
                    raise ValueError("Malformed ACL record")
                flags = u16(b, 0)
                if flags & 0xfff != active_handle:
                    continue
                boundary, body = (flags >> 12) & 3, b[4:]
                if boundary in (0, 2):
                    fragments[kind] = (row, body)
                elif boundary == 1 and kind in fragments:
                    first, previous = fragments[kind]
                    fragments[kind] = (first, previous + body)
                else:
                    result["issues"].append("unmatched_acl_fragment")
                    continue
                first, packet = fragments[kind]
                if len(packet) < 4 or len(packet) < u16(packet, 0) + 4:
                    continue
                fragments.pop(kind)
                if len(packet) != u16(packet, 0) + 4:
                    raise ValueError("Invalid L2CAP length")
                if u16(packet, 2) == 4 and len(packet) > 4:
                    if cutoff is not None and first["unix_us"] > cutoff:
                        result["later_att_messages_omitted"] += 1
                        continue
                    att = packet[4:]
                    result["att"].append(anchor(first) | {
                        "direction": "tx" if kind == 4 else "rx", "handle": active_handle,
                        "opcode": att[0], "att_hex": att.hex(),
                        "value_handle": u16(att, 1) if att[0] == 0x0a and len(att) == 3 else None,
                        "last_record": row["record"], "completed_unix_us": row["unix_us"],
                    })
        if fragments:
            result["issues"].append("incomplete_acl_fragment")
        if len(result["creates"]) != 1 or len(result["connections"]) != 1:
            result["issues"].append("expected_one_target_create_and_complete")
        if len(result["connections"]) == 1:
            connection = result["connections"][0]
            if connection["status"] or connection["role"] != 0:
                result["issues"].append("connection_not_successful_central")
            elif len(result["disconnects"]) != 1 or result["disconnects"][0]["status"] != 0:
                result["issues"].append("target_disconnect_not_observed")
            if len(result["creates"]) == 1:
                create = result["creates"][0]
                result["interval_within_request"] = any(
                    item["min_ms"] <= connection["interval_ms"] <= item["max_ms"]
                    for item in create["intervals"])
                if create["record"] >= connection["record"]:
                    result["issues"].append("connection_precedes_create")
            supervision = max([connection["supervision_ms"]] + [
                item["supervision_ms"] for item in result["updates"]
                if item["subevent"] == 3 and item["status"] == 0])
            result["hold_supervision_windows"] = (
                probe.get("hold_elapsed_seconds", 0) * 1000 / supervision if supervision else 0)
        att = result["att"]
        result["first_att"] = att[0] if att else None
        result["last_att"] = att[-1] if att else None
        result["fresh_read_confirmed"] = False
        if probe.get("read") and probe.get("read_started_utc"):
            start = datetime.fromisoformat(probe["read_started_utc"]).timestamp() * 1e6
            end = datetime.fromisoformat(probe["read_finished_utc"]).timestamp() * 1e6
            requests = [i for i, item in enumerate(att) if item["direction"] == "tx"
                        and item["opcode"] == 0x0a
                        and start <= item["unix_us"] <= end]
            if len(requests) == 1:
                request = att[requests[0]]
                response = next((item for item in att[requests[0] + 1:]
                                 if item["direction"] == "rx"), None)
                result["fresh_read_confirmed"] = bool(
                    response and response["opcode"] == 0x0b
                    and response["handle"] == request["handle"]
                    and response["completed_unix_us"] <= end
                    and response["att_hex"][2:] == probe["read"]["value_hex"])
                result["fresh_read_request"] = request
                result["fresh_read_response"] = response
        result["classification"] = "incomparable" if result["issues"] else "target_trace_recorded"
    except (OSError, ValueError, IndexError, struct.error) as exc:
        result["issues"].append(f"{type(exc).__name__}: {exc}")
    return result
