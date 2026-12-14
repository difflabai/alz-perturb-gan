"""Cycle 21 conversion — pertscan-style per-target gene-space
detection on GSE289721 (Hugi et al., bioRxiv 2026-12-09,
doi 10.64898/2026.12.09.772780), EVALUATION readout.

Split-half design (selection on half A, test on half B, seed 0,
200 permutations): per-target 50-gene space vs shared all-gene
space, Non-Targeting-split pseudo-target as the null arm.

Iteration 1 (2026-12-14): per-target z exceeds shared z in 5/6
targets (AGFG2 10.61 vs 4.84; EED 13.11 vs 4.89; INPP5D 47.76 vs
36.74; MS4A6A 35.14 vs 15.96; PVR 6.04 vs 4.15; RABEP1 27.60 vs
38.50 — the strongest target reverses, pertscan's reported
pattern). NT-split: per-target z -0.16 (p 0.54, null); shared
z 2.12 (p 0.035, borderline). All 6 targets detected in both
spaces — this screen's effects are large; the per-target gain
is margin, not count. Full log: notes/pertscan_gse289721.md.
"""
import json
from pathlib import Path

import pytest

RESULTS = Path(__file__).resolve().parent.parent / "notes" / "c21_pertscan_results.json"


@pytest.mark.skipif(not RESULTS.exists(), reason="pertscan results not generated yet (run scripts/c21_pertscan_gse289721.py)")
def test_pertscan_null_calibrated_and_per_target_margin():
    r = json.loads(RESULTS.read_text())["results"]
    nt = r["NT-split"]
    # calibration: the pseudo-target must stay null in per-target space
    assert abs(nt["per_target"]["z"]) < 3
    assert nt["per_target"]["p"] > 0.05
    # effect: per-target z beats shared z in at least 4 of 6 targets
    wins = sum(
        1 for k, v in r.items()
        if k != "NT-split" and v["per_target"]["z"] > v["shared"]["z"]
    )
    assert wins >= 4
