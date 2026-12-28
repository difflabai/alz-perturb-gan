# Cycle 27 — AD COMPASS / VINE-seq ANGPT2 check on local SEA-AD

Source: "Atlas scale and vessel enrichment make
non-interchangeable contributions to single-nucleus analysis of
the Alzheimer's disease vasculature", bioRxiv
10.1101/2025.08.11.668964 v2 (preprint). Script:
scripts/c27_angpt2_seaad_check.py; results:
data/c27_angpt2_seaad_results.json; test:
tests/test_angpt2_seaad_check.py (2 passed, 1 failed —
assertions unloosened; the failure is the result).

## The paper (read in full 2026-12-28 via OpenRxiv reader)
AD COMPASS: harmonized 14,709,641 nuclei / 2,030 donors from six
AD/aging releases. VINE-seq vessel enrichment in 101 of the same
ROSMAP donors: 822,424 nuclei, vascular fraction 41.7% vs 1.62%
(25.8x); median vascular nuclei per donor 3,149 (VINE) vs 75
(atlas). Donor breadth governs DEG discovery, per-donor depth
governs testable gene space and rare-subtype eligibility
(aaSMC ineligible in the atlas at any donor count; ~7,600
recruited donors extrapolated for 90% eligibility probability).
ANGPT2: VINE capillary amyloid A3/A0 log2FC +0.95 (raw P=0.0047,
nominal only); unenriched capillary ANGPT2 rises with Braak
(+0.31, adj P=0.016) and AD diagnosis (+0.38, adj P=0.042;
0.056 with ages >90 top-coded). External arms conflict: SEA-AD
Endo 1 (MTG NEBULA) ANGPT2 rises with CPS; CELLxGENE Census and
GSE125050 endothelial AD/control ratios are negative; Stereo-seq
spatial sections null (P=0.6, 6v6); bulk proteomics ANGPT2
estimate opposite-signed and imputation-heavy. Access: ADKP /
Synapse doi 10.7303/syn76188879, controlled donor-level data —
gated, not converted as a distribution.

## Our check (iteration 1, 2026-12-28)
Local SEA-AD AnG + LEC, Endothelial subclass (local annotation
is subclass-level, not Endo 1; regions are not their MTG —
cross-region, stated plainly). Donor units >=10 endothelial
cells; donor-mean log2 vs CPS_Global and ADNC; donor-level CPS
permutation (2,000x); 20 decile-matched random genes.
- AnG (1,047 cells, 39 donors): ANGPT2 rho_CPS +0.119
  (perm p95 0.325, p=0.471; random-gene p95 0.371),
  rho_ADNC +0.033. ANGPT1 rho_CPS -0.044 (p=0.784).
- LEC (316 cells, 12 donors): ANGPT2 rho_CPS +0.063
  (perm p95 0.581, p=0.855) — underpowered by construction;
  ANGPT1 donor means are constant-zero (gene effectively
  absent in LEC endothelium; Spearman undefined, reported
  as NaN, not as a result).

## Reading
Direction matches the paper's SEA-AD arm in both regions, at
a magnitude inside every null — the same pattern as the
paper's own conflicting external arms. NOT a refutation (their
positive arms are MTG Endo 1 / Braak / diagnosis contrasts at
atlas donor scale; ours is AnG+LEC subclass, n=39/12 donors).
It IS a failure of the cheap version: an ANGPT2 readout on
unenriched local SEA-AD cannot carry a vascular claim. The
transferable lesson is the paper's design result, adopted as
practice: for rare compartments, per-donor depth and donor
breadth are separate budgets — a distribution model of a rare
compartment needs an enriched distribution, not a bigger
unenriched one. Loop status: iteration 1 of 10, honest
partial; no further local lever (enriched data are ADKP-gated).
