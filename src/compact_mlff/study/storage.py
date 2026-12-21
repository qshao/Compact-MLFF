"""Atomic local records and content checks for restart and relocation."""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

from compact_mlff.data.split import sha256


def _finite(value):
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Nonfinite number in evidence")
    return number


def _unique_fields(pairs):
    record = dict(pairs)
    if len(record) != len(pairs):
        raise ValueError("Duplicate key in evidence")
    return record


def read(path, digest=None):
    path = Path(path)
    raw = path.read_bytes()
    if digest is not None and hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError(f"Changed file {path}")
    return json.loads(
        raw,
        object_pairs_hook=_unique_fields,
        parse_constant=_finite,
        parse_float=_finite,
    )


def write(path, data, *, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    tmp = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
            tmp = Path(f.name)
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        if replace:
            os.replace(tmp, path)
        else:
            # Publish once, even when two workers finish the same trial together.
            try:
                os.link(tmp, path)
            except FileExistsError:
                if path.is_symlink() or path.read_text() != text:
                    raise ValueError(f"Immutable record changed at {path}") from None
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def inventory(root):
    files = {}
    for path in sorted(root.rglob("*")):
        if path.is_symlink():
            raise ValueError("Symlinks are forbidden in evidence directories")
        if path.is_file() and path != root / "CONTENTS.json":
            files[str(path.relative_to(root))] = sha256(path)
    return files


def local_payload(root, name):
    """Permit nested native checkpoints only within their own trial directory."""
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or root.is_symlink():
        raise ValueError("Invalid model payload path")
    target = root / path
    if (
        not target.resolve().is_relative_to(root.resolve())
        or any((root / parent).is_symlink() for parent in path.parents)
        or target.is_symlink()
        or not target.is_file()
    ):
        raise ValueError("Invalid model payload path")
    return target


def verify(root):
    if inventory(root) != read(root / "CONTENTS.json"):
        raise ValueError("Missing, modified or extra file in model bundle")
    passport = read(root / "passport.json")
    payload = local_payload(root, passport["model"]["file"])
    if (
        payload.resolve().parent != root.resolve()
        or payload.is_symlink()
        or payload.stat().st_size != passport["winner"]["bytes"]
        or payload.stat().st_size != passport["model"]["bytes"]
        or sha256(payload) != passport["winner"]["sha256"]
        or passport["winner"]["sha256"] != passport["model"]["sha256"]
        or passport["application_validated"] is not False
    ):
        raise ValueError("Invalid model passport")
    return passport
