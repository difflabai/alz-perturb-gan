"""Cycle 28: ACO1 astrocyte check on local SEA-AD.
Ferreira et al. (bioRxiv 10.64898/2026.12.19.775465) report
astrocytic ACO1 as the only one of 26 citrate genes passing
FDR across the SEA-AD multiregion atlas, declining with
neuropathology progression, negative in all ten regions.
Assertions encode that direction on AnG plus clearance of
both nulls there; failures are the result."""
import json
from pathlib import Path
import pytest

RES = (Path(__file__).resolve().parent.parent / "data" /
       "c28_aco1_seaad_results.json")


@pytest.fixture(scope="module")
def results():
    if not RES.exists():
        pytest.skip("c28 ACO1 check not run yet")
    return json.loads(RES.read_text())


def test_ang_units_present(results):
    g = results["regions"]["AnG"]["genes"]["ACO1"]
    assert g["n_donors"] >= 20


def test_aco1_declines_with_cps_ang(results):
    g = results["regions"]["AnG"]["genes"]["ACO1"]
    assert g["rho_cps"] is not None and g["rho_cps"] < 0


def test_aco1_clears_nulls_ang(results):
    r = results["regions"]["AnG"]
    g = r["genes"]["ACO1"]
    assert abs(g["rho_cps"]) > g["perm_p95_abs"]
    rp = r["random_genes_cps"]["p95_abs"]
    if rp is not None:
        assert abs(g["rho_cps"]) > rp


def test_aco1_declines_with_cps_lec(results):
    g = results["regions"]["LEC"]["genes"]["ACO1"]
    assert g["rho_cps"] is not None and g["rho_cps"] < 0
