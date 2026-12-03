"""Verified manifest replacement; ordinary ZIP members retain their compressed bytes.

The narrow fast path follows PKWARE APPNOTE 4.3.7/12/16. Unusual legal ZIPs
use zipfile instead. CRC verification of an untrusted source still needs inflation;
header CRC agreement alone is not proof that compressed data is intact.
"""

from __future__ import annotations

import errno
import hashlib
import io
import json
import os
import struct
import tempfile
import threading
import zipfile
from collections.abc import Iterator
from concurrent.futures import CancelledError
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO

_LOCAL = struct.Struct("<4s5H3I2H")
_CENTRAL = struct.Struct("<4s6H3I5H2I")
_END = struct.Struct("<4s4H2IH")
_CHUNK = 1024 * 1024


def check_cancel(cancel: threading.Event | None) -> None:
    if cancel is not None and cancel.is_set():
        raise CancelledError("Metadata synchronization stopped; committed edits will resume")


@contextmanager
def bundle_lock(path: Path, cancel: threading.Event | None = None) -> Iterator[None]:
    """One writer/reader publication lease, shared by threads and local processes.

    Lock files are permanent: unlinking a locked inode would allow a second owner.
    No SQLite transaction is held while waiting for this filesystem lease.
    """
    folder = path.parent / ".emg-bundle-locks"
    folder.mkdir(exist_ok=True)
    lock_path = folder / hashlib.sha256(os.fsencode(os.path.normcase(path.name))).hexdigest()
    with lock_path.open("a+b") as handle:
        if os.name == "nt":
            import msvcrt

            if handle.seek(0, os.SEEK_END) == 0:
                handle.write(b"\0")
                handle.flush()

            def acquire() -> None:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)

            def release() -> None:
                handle.seek(0)
                msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def acquire() -> None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release() -> None:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

        wait = cancel or threading.Event()
        while True:
            check_cancel(cancel)
            try:
                acquire()
                break
            except OSError as exc:
                if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                    raise
                wait.wait(0.02)
        try:
            yield
        finally:
            release()


def sync_directory(path: Path) -> None:
    if os.name != "nt":
        fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)


def file_hash(path: Path, cancel: threading.Event | None = None) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            check_cancel(cancel)
            digest.update(chunk)
    return digest.hexdigest()


class _UseZipfile(Exception):
    """A legal ZIP feature outside the provable raw-copy subset."""


@dataclass(frozen=True)
class _Member:
    name: str
    start: int
    end: int
    central: bytes


def _layout(stream: BinaryIO) -> tuple[list[_Member], bytes, int]:
    """Parse and cross-check normal single-disk headers without inflating payloads."""
    stream.seek(0, os.SEEK_END)
    size = stream.tell()
    stream.seek(max(0, size - 65557))
    tail = stream.read()
    marker = tail.rfind(b"PK\x05\x06")
    if marker < 0 or len(tail) - marker < _END.size:
        raise _UseZipfile
    end = _END.unpack_from(tail, marker)
    _, disk, cd_disk, count_disk, count, cd_size, cd_start, comment_len = end
    end_at = size - len(tail) + marker
    if (
        disk
        or cd_disk
        or count_disk != count
        or count == 65535
        or cd_size == 0xFFFFFFFF
        or cd_start == 0xFFFFFFFF
        or marker + _END.size + comment_len != len(tail)
        or cd_start + cd_size != end_at
    ):
        raise _UseZipfile
    comment = tail[marker + _END.size :]
    stream.seek(cd_start)
    members = []
    for _ in range(count):
        raw = stream.read(_CENTRAL.size)
        if len(raw) != _CENTRAL.size or raw[:4] != b"PK\x01\x02":
            raise zipfile.BadZipFile("Invalid central directory")
        fields = _CENTRAL.unpack(raw)
        (
            _,
            _made,
            version,
            flags,
            method,
            _time,
            _date,
            crc,
            compressed,
            expanded,
            nlen,
            xlen,
            clen,
            member_disk,
            _internal,
            _external,
            offset,
        ) = fields
        suffix = stream.read(nlen + xlen + clen)
        if len(suffix) != nlen + xlen + clen:
            raise zipfile.BadZipFile("Truncated central directory")
        if (
            version > 20
            or flags & ~0x800
            or method not in (0, 8)
            or xlen
            or member_disk
            or max(compressed, expanded, offset) == 0xFFFFFFFF
        ):
            raise _UseZipfile
        name = suffix[:nlen]
        cursor = stream.tell()
        stream.seek(offset)
        header = stream.read(_LOCAL.size)
        if len(header) != _LOCAL.size or header[:4] != b"PK\x03\x04":
            raise zipfile.BadZipFile("Invalid local header")
        local = _LOCAL.unpack(header)
        if local[-1]:
            raise _UseZipfile
        if (
            local[1:9] != (version, flags, method, _time, _date, crc, compressed, expanded)
            or local[9] != nlen
            or stream.read(nlen) != name
        ):
            raise zipfile.BadZipFile("Local header differs from directory")
        if method == 0 and compressed != expanded:
            raise zipfile.BadZipFile("Stored member size mismatch")
        decoded = name.decode("utf-8" if flags & 0x800 else "cp437")
        if "\0" in decoded:
            raise zipfile.BadZipFile("NUL in member name")
        members.append(
            _Member(decoded, offset, offset + _LOCAL.size + nlen + compressed, raw + suffix)
        )
        stream.seek(cursor)
    if stream.tell() != cd_start + cd_size:
        raise zipfile.BadZipFile("Central directory size mismatch")
    members.sort(key=lambda item: item.start)
    previous = 0
    for item in members:
        if item.start < previous or item.end > cd_start:
            raise zipfile.BadZipFile("Overlapping ZIP members")
        if item.start != previous:
            raise _UseZipfile
        previous = item.end
    if previous != cd_start:
        raise _UseZipfile
    return members, comment, cd_start


def _manifest_bytes(path: Path, updates: dict) -> bytes:
    with zipfile.ZipFile(path) as archive:
        names = archive.namelist()
        if len(names) != len(set(names)):
            raise zipfile.BadZipFile("Duplicate ZIP member names")
        try:
            manifest = json.loads(archive.read("manifest.json"))
        except (KeyError, UnicodeDecodeError, json.JSONDecodeError):
            manifest = {}
        if not isinstance(manifest, dict):
            manifest = {}
    manifest.update(updates)
    if manifest.get("notes") is None:
        manifest.pop("notes", None)
    return json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8")


def _raw_copy(
    source: Path, target: Path, manifest: bytes, expected_hash: str, cancel: threading.Event | None
) -> str:
    small = io.BytesIO()
    with zipfile.ZipFile(small, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("manifest.json", manifest)
    small_members, _, _ = _layout(small)
    replacement = small_members[0]
    source_digest, output_digest = hashlib.sha256(), hashlib.sha256()
    with source.open("rb") as src, target.open("wb") as dst:
        members, comment, _ = _layout(src)
        if not any(item.name == "manifest.json" for item in members):
            raise _UseZipfile
        directories = []

        def write(data: bytes) -> None:
            dst.write(data)
            output_digest.update(data)

        src.seek(0)
        for member in members:
            offset = dst.tell()
            if offset >= 0xFFFFFFFF:
                raise _UseZipfile
            changed = member.name == "manifest.json"
            remaining = member.end - member.start
            while remaining:
                check_cancel(cancel)
                data = src.read(min(remaining, _CHUNK))
                if not data:
                    raise zipfile.BadZipFile("Truncated member")
                source_digest.update(data)
                if not changed:
                    write(data)
                remaining -= len(data)
            if changed:
                write(small.getvalue()[: replacement.end])
            directory = bytearray(replacement.central if changed else member.central)
            struct.pack_into("<I", directory, 42, offset)
            directories.append(directory)
        while data := src.read(_CHUNK):
            check_cancel(cancel)
            source_digest.update(data)
        if source_digest.hexdigest() != expected_hash:
            raise OSError("Bundle content changed before metadata synchronization")
        cd_start = dst.tell()
        for directory in directories:
            write(directory)
        cd_size = dst.tell() - cd_start
        if max(cd_start, cd_size) >= 0xFFFFFFFF:
            raise _UseZipfile
        write(
            _END.pack(
                b"PK\x05\x06", 0, 0, len(members), len(members), cd_size, cd_start, len(comment)
            )
        )
        write(comment)
        dst.flush()
        os.fsync(dst.fileno())
    return output_digest.hexdigest()


def _standard_copy(
    source: Path, target: Path, manifest: bytes, cancel: threading.Event | None
) -> None:
    with zipfile.ZipFile(source) as zin, zipfile.ZipFile(target, "w") as zout:
        zout.comment = zin.comment
        zout.writestr("manifest.json", manifest, compress_type=zipfile.ZIP_DEFLATED)
        for info in zin.infolist():
            if info.filename == "manifest.json":
                continue
            new = zipfile.ZipInfo(info.filename, info.date_time)
            new.compress_type, new.external_attr = info.compress_type, info.external_attr
            new.comment, new.internal_attr = info.comment, info.internal_attr
            new.create_system = info.create_system
            new.file_size = info.file_size
            with zin.open(info) as src, zout.open(new, "w") as dst:
                while data := src.read(_CHUNK):
                    check_cancel(cancel)
                    dst.write(data)
    with target.open("r+b") as stream:
        os.fsync(stream.fileno())


@dataclass(frozen=True)
class PreparedMetadataZip:
    path: Path
    sha256: str
    size: int
    mtime_ns: int
    raw_copy: bool


def metadata_temp_prefix(path: Path) -> str:
    identity = hashlib.sha256(os.fsencode(os.path.normcase(path.name))).hexdigest()
    return f".emg-metadata-{identity}-"


def prepare_metadata_zip(
    source: Path,
    updates: dict,
    *,
    expected_hash: str,
    crc_verified: bool,
    cancel: threading.Event | None = None,
) -> PreparedMetadataZip:
    """Build and validate a same-directory candidate without changing the formal bundle."""
    manifest = _manifest_bytes(source, updates)
    if not crc_verified:
        with zipfile.ZipFile(source) as archive:
            for info in archive.infolist():
                with archive.open(info) as stream:
                    while stream.read(_CHUNK):
                        check_cancel(cancel)
    fd, name = tempfile.mkstemp(
        prefix=metadata_temp_prefix(source), suffix=".tmp", dir=source.parent
    )
    os.close(fd)
    target = Path(name)
    try:
        raw_copy = True
        try:
            digest = _raw_copy(source, target, manifest, expected_hash, cancel)
        except _UseZipfile:
            raw_copy = False
            if file_hash(source, cancel) != expected_hash:
                raise OSError("Bundle changed before metadata synchronization") from None
            _standard_copy(source, target, manifest, cancel)
            digest = file_hash(target, cancel)
        validate_candidate(target, digest, manifest, raw_copy, cancel)
        current = target.stat()
        return PreparedMetadataZip(target, digest, current.st_size, current.st_mtime_ns, raw_copy)
    except BaseException:
        target.unlink(missing_ok=True)
        raise


def validate_candidate(
    path: Path, digest: str, manifest: bytes, raw_copy: bool, cancel: threading.Event | None = None
) -> None:
    if file_hash(path, cancel) != digest:
        raise OSError("Temporary metadata ZIP hash mismatch")
    if raw_copy:
        with path.open("rb") as stream:
            _layout(stream)
    with zipfile.ZipFile(path) as archive:
        if archive.read("manifest.json") != manifest:
            raise zipfile.BadZipFile("Temporary manifest differs from committed metadata")
        if not raw_copy:
            for info in archive.infolist():
                with archive.open(info) as stream:
                    while stream.read(_CHUNK):
                        check_cancel(cancel)
