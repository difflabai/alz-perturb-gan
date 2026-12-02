import json

import numpy as np
import pandas as pd
import pytest

from paper_watch.drug_screen.injury_screen.analyze import (
    HERE,
    distance_score,
    measurements,
)
from paper_watch.drug_screen.injury_screen.identity import (
    condition_key,
    load_identities,
)


def test_published_numeric_rows_survive_gaps_in_controls():
    table = [("group",), (0.7,), (None,), (1.3,), ("next section",)]
    assert measurements(table, 1, 4, 1).tolist() == [0.7, 1.3]


def test_gap_penalizes_overshoot_and_supports_both_directions():
    assert distance_score([1.5], [1], [2]) == 0.5
    assert distance_score([0.5], [1], [2]) == 0.5
    assert distance_score([3], [1], [2]) == -1
    assert distance_score([0.875], [1], [0.5]) == 0.75
    with pytest.raises(ValueError):
        distance_score([1], [1], [1])


def test_coverage_and_locked_gate_are_recoverable_from_released_table():
    frame = pd.read_csv(HERE / "phenotypes.csv").set_index("condition")
    ranks = pd.read_csv(HERE / "shortlist.csv")
    ids = load_identities()
    assert {condition_key(c) for c in frame.index} == set(ids)
    assert len(frame) == 64
    assert (frame["impedance_wells"].sum(), frame["neurons_wells"].sum()) == (755, 768)
    assert frame.loc["SGSH", "astrocytes_wells"] == 0
    assert frame.loc["Carbamazepine (5uM)", "impedance_wells"] == 0
    assert frame.loc["Carbamazepine", "dose_um"] == 100
    assert frame.loc["Carbamazepine (5uM)", "dose_um"] == 5
    endpoints = ["neurons", "astrocytes", "impedance"]
    worst = frame[[e + "_score" for e in endpoints]].min(axis=1, skipna=False)
    halves = frame[[e + h for e in endpoints for h in ["_half1", "_half2"]]].min(
        axis=1, skipna=False
    )
    complete = frame[[e + "_wells" for e in endpoints]].min(axis=1) >= 4
    passed = complete & (worst >= 0.25) & (halves > 0) & frame.status.eq("matched")
    assert int(complete.sum()) == 57
    assert int((complete & frame.status.eq("matched")).sum()) == 29
    assert (
        worst[passed].sort_values(ascending=False).index.tolist()
        == ranks.condition.tolist()
    )
    assert len(ranks) == 5
    info = json.loads((HERE / "checks.json").read_text())
    assert all(a["same_direction_plates"] == 7 for a in info["controls"].values())
    np.testing.assert_allclose(ranks.weakest_mean, worst.loc[ranks.condition])
