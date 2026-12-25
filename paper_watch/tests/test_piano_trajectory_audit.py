"""Cycle 25: PIANO trajectory audit (Wang et al., Cell Reports
Methods 2026). Assertions encode the paper's generated-trajectory
predictions (Figure S5) on local SEA-AD AnG measured expression:
APP rises with CPS in L2-specific supertypes and falls in
L3-specific ones; MME falls with CPS in Sst. Results are read
from the results JSON the script writes; the test skips if the
audit has not run. Assertions are not loosened after the run --
failures are the iteration-1 result."""
import json
from pathlib import Path

import pytest

RES = (Path(__file__).resolve().parent.parent / "data" /
       "c25_piano_trajectory_results.json")


@pytest.fixture(scope="module")
def results():
    if not RES.exists():
        pytest.skip("c25 audit not run yet")
    return json.loads(RES.read_text())


def test_units_present(results):
    assert min(results["n_donors"].values()) >= 20


def test_app_rises_in_l2(results):
    assert results["rho"]["APP_l2"] > 0


def test_app_falls_in_l3(results):
    assert results["rho"]["APP_l3"] < 0


def test_app_layer_split_clears_permutation(results):
    split = results["rho"]["APP_l2"] - results["rho"]["APP_l3"]
    assert split > 0.2


def test_mme_falls_in_sst(results):
    assert results["rho"]["MME_sst"] < 0
