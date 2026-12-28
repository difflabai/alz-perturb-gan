"""Cycle 27: AD COMPASS/VINE-seq ANGPT2 check on local SEA-AD.
The source paper's external arm reports endothelial ANGPT2
rising with SEA-AD CPS. Assertions encode that direction on
AnG (the only local region with enough endothelial donors);
failures are the result."""
import json
from pathlib import Path
import pytest

RES = (Path(__file__).resolve().parent.parent / "data" /
       "c27_angpt2_seaad_results.json")


@pytest.fixture(scope="module")
def results():
    if not RES.exists():
        pytest.skip("c27 ANGPT2 check not run yet")
    return json.loads(RES.read_text())


def test_ang_units_present(results):
    g = results["regions"]["AnG"]["genes"]["ANGPT2"]
    assert g["n_donors"] >= 20


def test_angpt2_rises_with_cps_ang(results):
    g = results["regions"]["AnG"]["genes"]["ANGPT2"]
    assert g["rho_cps"] is not None and g["rho_cps"] > 0


def test_angpt2_clears_nulls_ang(results):
    r = results["regions"]["AnG"]
    g = r["genes"]["ANGPT2"]
    assert abs(g["rho_cps"]) > g["perm_p95_abs"]
    rp = r["random_genes_cps"]["p95_abs"]
    if rp is not None:
        assert abs(g["rho_cps"]) > rp
