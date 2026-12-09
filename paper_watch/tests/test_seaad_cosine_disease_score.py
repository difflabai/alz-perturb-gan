"""Cycle 19 conversion — cosine-similarity disease score readout.

Anwer et al., bioRxiv 2026-11-30, doi 10.64898/2026.11.30.770139:
per-cell score = cos(cell, AD reference) - cos(cell, NCI reference),
references built from SEA-AD, scored cross-cohort on ROSMAP
(global AUC 0.67; reverse design 0.75, severe 0.95).

Here: donor-split within local SEA-AD LEC — references from train
donors only, held-out donors scored; arms = real vs shuffled
donor-label references. Readout conversion (no GAN training):
the score is the arm a trained model's generated cells will be
scored with next; this test establishes it beats its shuffle
on data we hold before that use.

Iteration 1 (2026-12-09, seed 0, <=1000 cells/donor, pooled
subtypes, no batch correction): real donor AUC 0.586 vs shuffled
0.471; donor-mean score vs CPS Spearman +0.299 vs shuffled -0.047
(n=17 held-out donors: 7 dementia / 10 no-dementia). Direction
matches the paper; magnitude below theirs (LEC only, pooled
subtypes, no ComBat). NOT proven — assertions below encode the
shuffle margin only, not the paper's AUC.
"""
import json
from pathlib import Path
import pytest

RESULTS = Path(__file__).resolve().parent.parent / "notes" / "c19_cosine_sanity_results.json"

@pytest.mark.skipif(not RESULTS.exists(), reason="cosine sanity results not generated yet (run scripts/c19_cosine_score_sanity.py)")
def test_cosine_score_beats_shuffled_references():
    r = json.loads(RESULTS.read_text())
    assert r["real"]["auc_donor"] > r["shuffled"]["auc_donor"]
    assert r["real"]["spearman_vs_CPS"] > r["shuffled"]["spearman_vs_CPS"]
