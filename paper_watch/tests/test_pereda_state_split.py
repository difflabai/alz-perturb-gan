"""Cycle 20 conversion — Pereda Serras et al. glial-state split.

Pereda Serras, Chun, Espinoza et al., bioRxiv 2026-12-07, doi
10.64898/2026.12.07.772054: integrated DLPFC atlas, 4.2M nuclei,
583 donors — sex tracks glial STATE ABUNDANCE (complement-high
homeostatic-retaining microglial state more abundant in females
at every stage; lipid-processing DAM-like state expands with AD),
APOE4 tracks NO abundance change but shifts inflammatory /
interferon PROGRAMS within states.

Here: outline replication on local SEA-AD LEC Immune cells with
canonical proxy programs (the paper's own state gene lists were
not available — bioRxiv full text Cloudflare-blocked 2026-12-11;
abstract read via OpenAlex). Script:
scripts/c20_pereda_state_split.py (h5py CSR streaming; two
anndata-backed attempts OOM-killed on this host, logged).

Iteration 1 (2026-12-11, n=34 donors, 11,791 Immune cells):
HONEST NEGATIVE at this scale — female-minus-male complement
share -0.009 (permutation p 0.73); share vs ADNC Spearman -0.34
(opposite the paper's direction); lipid vs ADNC -0.11; APOE4 vs
interferon -0.08. Caveats: LEC is not DLPFC; the ABC "Immune"
subclass merges microglia and PVM (cycle 13's SORL1 warning);
proxy programs are not the paper's state lists; the per-cell
argmax share is a crude stand-in for their state calls.
Assertions below encode only the plumbing (results exist, donor
counts and ranges sane) — NOT the paper's effects, which this
toy did not reproduce. No biological claim rests on it.
Named lever (one change, iteration 2): microglia-only
compartment in a DLPFC-like region with the paper's actual
state gene lists, once the full text is reachable.
"""
import json
from pathlib import Path
import pytest

RESULTS = Path(__file__).resolve().parent.parent / "notes" / "c20_pereda_results.json"

@pytest.mark.skipif(not RESULTS.exists(), reason="Pereda sanity results not generated yet (run scripts/c20_pereda_state_split.py)")
def test_pereda_state_split_plumbing():
    r = json.loads(RESULTS.read_text())
    s = r["summary"]
    assert s["n_donors"] >= 25
    assert s["n_female"] + s["n_male"] == s["n_donors"]
    for row in r["donors"]:
        assert 0.0 <= row["compl_share"] <= 1.0
        assert row["n"] >= 25
