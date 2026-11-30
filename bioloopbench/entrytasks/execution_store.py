"""Local POSIX storage for a single locked evaluation run."""

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import tempfile

from ..validate import parse_json
from .preflight import digest_json


def read(path):
    return parse_json(path.read_bytes())


def sync_dir(path):
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def ensure_dir(path):
    if not path.exists():
        ensure_dir(path.parent)
        path.mkdir(mode=0o700, exist_ok=True)
        sync_dir(path.parent)


@contextmanager
def atomic_writer(path):
    ensure_dir(path.parent)
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=".pending-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        sync_dir(path.parent)
    finally:
        Path(name).unlink(missing_ok=True)


def put(path, value):
    with atomic_writer(path) as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)


def seal(record):
    return {**record, "sha256": digest_json(record)}


def checked(path):
    record = read(path)
    if not isinstance(record, dict):
        raise ValueError(f"Expected a checksummed record: {path.name}")
    checksum = record.pop("sha256", None)
    if checksum != digest_json(record):
        raise ValueError(f"Invalid checksum: {path.name}")
    return record


@contextmanager
def exclusive(run):
    fd = os.open(run, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("Evaluation run is already locked") from exc
        yield
    finally:
        os.close(fd)
