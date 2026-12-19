"""Resolve project resources independently of editable or wheel installation."""
import os
from pathlib import Path


def project_root(start=None):
    explicit=os.environ.get('COMPACT_MLFF_ROOT')
    if explicit:
        root=Path(explicit).expanduser().resolve()
        if not (root/'pyproject.toml').is_file():
            raise ValueError('COMPACT_MLFF_ROOT must point to the project directory')
        return root
    beginning=Path.cwd() if start is None else Path(start).resolve()
    if beginning.is_file():beginning=beginning.parent
    for candidate in [beginning,*beginning.parents]:
        if ((candidate/'pyproject.toml').is_file()
            and ((candidate/'codex_compact_mlff_spec_v1_2.md').is_file()
                 or (candidate/'src/compact_mlff/project.py').is_file())):
            return candidate
    # Preserve direct API use from the editable development checkout.
    source=Path(__file__).resolve().parents[2]
    if (source/'pyproject.toml').is_file():return source
    raise ValueError('Run from a Compact-MLFF project or set COMPACT_MLFF_ROOT explicitly')
