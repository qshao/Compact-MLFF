"""Atomic local records and content checks for restart and relocation."""

import json
import os
import tempfile
from pathlib import Path

from compact_mlff.data.split import sha256


def read(path, digest=None):
    path = Path(path)
    if digest is not None and sha256(path) != digest:
        raise ValueError(f"Changed file {path}")
    return json.loads(path.read_text())


def write(path, data, *, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n"
    if path.exists() and not replace:
        if path.read_text() != text:
            raise ValueError(f"Immutable record changed at {path}")
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(f.name, path)


def inventory(root):
    return {
        str(p.relative_to(root)): sha256(p)
        for p in sorted(root.rglob("*"))
        if p.is_file() and p != root / "CONTENTS.json"
    }


def local_payload(root, name):
    """Permit nested native checkpoints only within their own trial directory."""
    path = Path(name)
    if path.is_absolute() or ".." in path.parts or root.is_symlink():
        raise ValueError("Invalid model payload path")
    target = root / path
    if (
        not target.resolve().is_relative_to(root.resolve())
        or target.is_symlink()
        or not target.is_file()
    ):
        raise ValueError("Invalid model payload path")
    return target


def verify(root):
    if any(p.is_symlink() for p in root.rglob("*")):
        raise ValueError("Symlinks are forbidden inside model bundles")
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
