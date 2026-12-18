"""Cycle 23: Macro context-specificity audit results exist and
are internally consistent (honest ranges, not tuned margins)."""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_macro_context_results_present_and_consistent():
    p = ROOT / "data" / "c23_macro_context_results.json"
    assert p.exists(), "run scripts/c23_macro_context_audit.py first"
    r = json.loads(p.read_text())
    assert r["n_cells"] == 12751
    assert set(r["targets"]) == {"AGFG2", "EED", "INPP5D", "MS4A6A", "PVR", "RABEP1"}
    assert len(r["libraries"]) == 4
    # single-context fraction is a proportion
    assert 0.0 <= r["frac_pairs_single_library"] <= 1.0
    # cross-context agreement cannot exceed the split-half ceiling
    # by construction of the audit's claim (checked, not asserted
    # as a biological result)
    assert r["mean_cross_library_cosine"] < r["split_half_ceiling_cosine_mean"]
    assert r["total_target_gene_pairs_hit_any_library"] > 0
