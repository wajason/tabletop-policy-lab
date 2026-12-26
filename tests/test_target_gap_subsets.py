import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "cp"))
from target_gap_subsets import ROWS, select  # noqa: E402


def pool(n=1600, seed=1):
    r = np.random.default_rng(seed)
    return pd.DataFrame({"episode": np.arange(n), "block": r.choice(["green_block", "blue_block", "red_block"], n),
                         "form": r.choice(["name", "color"], n), "row": r.integers(0, 3, n), "col": r.integers(0, 3, n)})


@pytest.mark.parametrize("name", list(ROWS))
def test_same_size_and_only_the_allowed_rows(name):
    eps = pool()
    keep = select(eps, ROWS[name], 48, np.random.default_rng(0))
    t = eps[eps.episode.isin(keep)]
    assert len(keep) == len(set(keep)) == 288
    assert set(t.row) == set(ROWS[name])
    assert (t.groupby(["block", "form"]).size() == 48).all()
    assert t.groupby(["block", "row", "col"]).size().min() >= 3


def test_too_small_a_pool_is_refused():
    with pytest.raises(SystemExit):
        select(pool(100), ROWS["gap1"], 48, np.random.default_rng(0))
