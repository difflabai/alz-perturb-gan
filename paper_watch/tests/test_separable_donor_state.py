"""Cycle 28: separable donor-state audit on local SEA-AD.
"The Separable Organization of Molecular Variation in the
Brain" (bioRxiv 10.64898/2026.12.17.774981) claims donor
molecular variation is separable: one donor state seen
through invariant cell-type mappings, 72% of reproducible
variance. Weakest testable form on local data: a donor's
deviation profile in one subclass resembles the SAME donor's
profile in other subclasses beyond a donor-label permutation
null. Assertions encode that on AnG; failures are the
result."""
import json
from pathlib import Path
import pytest

RES = (Path(__file__).resolve().parent.parent / "data" /
       "c28_separable_donor_state_results.json")


@pytest.fixture(scope="module")
def results():
    if not RES.exists():
        pytest.skip("c28 separable audit not run yet")
    return json.loads(RES.read_text())


def test_ang_units_present(results):
    r = results["regions"]["AnG"]
    assert r["n_donors"] >= 30 and r["n_subclasses"] >= 6


def test_coherence_positive_ang(results):
    r = results["regions"]["AnG"]
    assert r["coherence"] is not None and r["coherence"] > 0


def test_coherence_clears_null_ang(results):
    r = results["regions"]["AnG"]
    assert r["coherence"] > r["null_p95"]
