"""Cycle 26: PIANO trajectory audit, iteration 2 — per-supertype
trajectories (the cycle-25 queued refinement). Assertions encode
PIANO's generated-trajectory predictions (Figure S5) at the
resolution the paper itself names: APP rises with CPS in EACH
L2-specific supertype (L2/3 IT_1, L2/3 IT_6) and falls in EACH
L3-specific one (L2/3 IT_10, L2/3 IT_13); MME falls with CPS in
Sst in AnG and in the added LEC arm. Results are read from the
results JSON; the test skips if the audit has not run.
Assertions are not loosened after the run — failures are the
iteration-2 result."""
import json
from pathlib import Path

import pytest

RES = (Path(__file__).resolve().parent.parent / "data" /
       "c26_piano_trajectory_iter2_results.json")


@pytest.fixture(scope="module")
def results():
    if not RES.exists():
        pytest.skip("c26 iter2 audit not run yet")
    return json.loads(RES.read_text())


def test_ang_units_present(results):
    n = results["regions"]["AnG"]["n_donors"]
    assert min(v for v in n.values() if v) >= 15


def test_app_rises_in_it1(results):
    assert results["regions"]["AnG"]["rho"]["APP_it1"] > 0


def test_app_rises_in_it6(results):
    assert results["regions"]["AnG"]["rho"]["APP_it6"] > 0


def test_app_falls_in_it10(results):
    assert results["regions"]["AnG"]["rho"]["APP_it10"] < 0


def test_app_falls_in_it13(results):
    assert results["regions"]["AnG"]["rho"]["APP_it13"] < 0


def test_mme_falls_in_sst_ang(results):
    assert results["regions"]["AnG"]["rho"]["MME_sst"] < 0


def test_mme_falls_in_sst_lec(results):
    assert results["regions"]["LEC"]["rho"]["MME_sst"] < 0
