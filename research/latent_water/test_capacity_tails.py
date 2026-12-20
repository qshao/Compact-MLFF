import numpy as np
import pytest

from capacity_scope import scope
from capacity_tails import distribution, summary


def test_force_spike_and_geometry_strata():
    df = np.zeros((20, 3, 3))
    df[12, 1] = [3, 4, 0]
    ids = list(range(len(df)))
    record = summary(df, np.zeros(len(df)), ids, ["O", "H", "H"])
    assert record["atom_vector"]["max"] == 5
    assert record["worst_atom_frame"] == 12
    assert record["frames"][12]["atom_index"] == 1
    assert record["frame_rmse"]["p75"] == 0
    assert record["frame_rmse"]["worst_5pct_mean"] == pytest.approx(5 / 3)
    geometry = [
        {"id": k, "assignment_error": "ambiguous" if k == 12 else None} for k in ids
    ]
    split = scope(geometry, record["frames"])
    assert split["assigned"]["component_rmse"] == 0
    assert split["all"]["component_rmse"] == pytest.approx(5 / np.sqrt(180))
    with pytest.raises(ValueError):
        scope(geometry[::-1], record["frames"])


def test_invalid_errors():
    with pytest.raises(ValueError):
        distribution([0, np.nan])
    with pytest.raises(ValueError):
        distribution([])
