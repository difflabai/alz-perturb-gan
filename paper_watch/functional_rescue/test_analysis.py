import csv
import json

import numpy as np
import pytest

from paper_watch.functional_rescue.analyze import HERE, fit_assay, frozen_ranks
from paper_watch.functional_rescue.digitize import summarize


def test_donor_transcription_reproduces_independent_figure_legends():
    with (HERE / "donors.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len({r["donor"] for r in rows}) == 19
    assert sum(r["donor"].startswith("AD_") for r in rows) == 12
    for measure, printed in [
        ("calcium_1h", -4.80),
        ("calcium_24h", -9.85),
        ("ros_1h", -16.66),
        ("ros_24h", -26.05),
    ]:
        assert np.mean([float(r[measure]) for r in rows]) == pytest.approx(
            printed, abs=0.005
        )


def test_held_donor_cannot_change_its_own_predictions():
    with (HERE / "donors.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    draws = np.random.default_rng(3).integers(len(rows), size=(100, len(rows)))
    _, original = fit_assay(rows, "calcium", draws)
    rows[2]["calcium_24h"] = "99"
    _, changed = fit_assay(rows, "calcium", draws)
    assert original[2][4:] == changed[2][4:]
    assert original[0][4:] != changed[0][4:]


def test_frozen_ranks_use_the_published_cutoff():
    ranks = frozen_ranks()
    assert ranks == json.loads((HERE / "results.json").read_text())["frozen_tau_screen"]
    assert all(r["assayed"] for r in ranks.values())
    assert {name for name, r in ranks.items() if r["selected"]} == {"efavirenz"}
    assert all((r["ranks"]["network"] <= 10) == r["selected"] for r in ranks.values())


def test_undefined_or_unresolved_injury_gap():
    assert summarize(np.array([1.19, 1.34, 1.90]), 0.02) == ("NA", "NA", "NA")
    assert summarize(np.array([1.10, 1.09, 1.8]), 0.02) == ("NA", "NA", "NA")
    value, low, high = map(float, summarize(np.array([3.0, 1.0, 2.0]), 0.02))
    assert low < value == 0.5 < high
