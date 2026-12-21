"""Repeat the atomwise router's NVE and derivative tests with neighborhood gates."""

import time
from functools import partial
from multiprocessing import get_context

from compact_mlff.study.storage import write

from ..routing.dynamics import check
from .model import NeighborhoodHybrid
from .probe import OUT

if __name__ == "__main__":
    while not (OUT / "results.json").exists():
        time.sleep(10)
    with get_context("fork").Pool(4) as pool:
        results = pool.map(
            partial(check, root=OUT, calculator=NeighborhoodHybrid),
            [(10, 1.0), (20, 1.0), (30, 1.0), (20, 0.5)],
        )
    write(OUT / "dynamics.json", results)
