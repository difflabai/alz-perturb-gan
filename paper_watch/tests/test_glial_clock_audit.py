"""Cycle 29: glial clock dissociation audit on local SEA-AD.
Thumar & Mathys (bioRxiv 10.64898/2026.12.17.774903) report
published glial clocks track chronological age across
adulthood (rho 0.63-0.70) but not within late life (rho
0.00-0.09 among older donors without pathologic AD), while
age-adjusted clock scores still rise with AD pathology
(+0.64 to +1.00 yr per Braak stage). We hold no clock
weights; the audit tests the dissociation's precondition
with one estimator for both targets: LOO ridge on donor x
subclass pseudobulk should carry little age signal and more
CPS signal in this late-life cohort, and FKBP5 (their named
shared contributor) should rise with CPS/Braak.
Assertions encode that structure on AnG; failures are the
result."""
import json
from pathlib import Path
import pytest

RES = (Path(__file__).resolve().parent.parent / "data" /
       "c29_glial_clock_results.json")


@pytest.fixture(scope="module")
def results():
    if not RES.exists():
        pytest.skip("c29 glial clock audit not run yet")
    return json.loads(RES.read_text())


def _subs(results, region):
    return results["regions"][region]["subclasses"]


def test_ang_units_present(results):
    subs = _subs(results, "AnG")
    for s in ("Astrocyte", "Immune", "Oligodendrocyte", "OPC"):
        assert subs[s]["n_donors"] >= 20


def test_ang_cps_beats_age_on_average(results):
    subs = _subs(results, "AnG")
    age = [subs[s]["age_rho"] for s in subs if "age_rho" in subs[s]]
    cps = [subs[s]["cps_rho"] for s in subs if "cps_rho" in subs[s]]
    assert len(age) >= 3 and sum(cps) / len(cps) > sum(age) / len(age)


def test_ang_age_weak(results):
    subs = _subs(results, "AnG")
    age = [abs(subs[s]["age_rho"]) for s in subs if "age_rho" in subs[s]]
    assert sum(age) / len(age) < 0.35


def test_fkbp5_rises_with_pathology_ang(results):
    subs = _subs(results, "AnG")
    rhos = [subs[s]["fkbp5"]["rho_cps"] for s in subs
            if subs[s].get("fkbp5", {}).get("rho_cps") is not None]
    assert rhos and sum(rhos) / len(rhos) > 0
