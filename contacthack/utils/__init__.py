"""Deterministic seeding and atomic file writes."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np


def seed_for(*parts) -> int:
    """A stable 63-bit seed from any parts with a deterministic repr, identical on every machine."""
    return int.from_bytes(hashlib.blake2b(repr(parts).encode(), digest_size=8).digest(), "little") >> 1


def rng_for(*parts) -> np.random.Generator:
    return np.random.default_rng(seed_for(*parts))


def _replace_atomically(path: Path, write, suffix=""):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=suffix)
    os.close(fd)
    write(tmp)
    os.replace(tmp, path)


def atomic_write_bytes(path: Path, data: bytes):
    def write(tmp):
        with open(tmp, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
    _replace_atomically(path, write)


def atomic_savez(path: Path, **arrays):
    _replace_atomically(path, lambda tmp: np.savez_compressed(tmp, **arrays), suffix=".npz")


def _jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, Path):
        return str(o)
    raise TypeError(type(o))


def atomic_json(path: Path, obj):
    atomic_write_bytes(path, json.dumps(obj, indent=2, sort_keys=True, default=_jsonable).encode())


def config_hash(obj) -> str:
    return hashlib.blake2b(json.dumps(obj, sort_keys=True, default=_jsonable).encode(), digest_size=6).hexdigest()
