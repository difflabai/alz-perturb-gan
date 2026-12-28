"""Cycle 24: DAM population-shift audit (Li et al., Research
Square 2026-12-17). Assertions encode the paper's qualitative
predictions on local SEA-AD, not proven margins: this is an
iteration-1 audit; results are read from the results JSON the
script writes, and the test skips if the audit has not run."""
import json
from pathlib import Path

import pytest

RES = (Path(__file__).resolve().parent.parent / "data" /
       "c24_dam_population_shift_results.json")


@pytest.fixture(scope="module")
def results():
    if not RES.exists():
        pytest.skip("c24 audit not run yet")
    return json.loads(RES.read_text())


def test_units_present(results):
    assert results["n_units"] >= 20


def test_population_intensity_beats_fraction(results):
    s = results["spearman_vs_adnc"]
    assert s["pop_intensity"] > s["dam_fraction"]


def test_homeostatic_shift_positive(results):
    assert results["spearman_vs_adnc"]["homeo_shift"] > 0


def test_population_intensity_clears_nulls(results):
    s = results["spearman_vs_adnc"]["pop_intensity"]
    assert s > results["perm_null_pop_intensity"]["p95"]
    rp = results["random_programme_rho_p95"]["pop_intensity"]
    if rp is not None:
        assert s > rp
