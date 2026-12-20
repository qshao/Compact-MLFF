"""Build the full development response cache, never the final split."""
from pathlib import Path

from compact_mlff.study.bundle import device

from prepare import prepare

if __name__ == "__main__":
    with device(0):
        prepare(Path("runs/full_cache"), "cuda", 1270, 158)
