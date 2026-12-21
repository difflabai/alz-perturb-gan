# Cycle 24 — DAM population-shift audit

Source: Li, Xu, Zheng et al., Research Square 2026-12-17, doi
10.21203/rs.3.rs-11535428/v1. Script:
scripts/c24_dam_population_shift.py; results:
data/c24_dam_population_shift_results.json; test:
tests/test_dam_population_shift.py (2 passed, 2 failed —
assertions unloosened; the failures ARE the iteration-1 result).

## Design
Local SEA-AD AnG + LEC, Immune-subclass cells, house DAM gene
set (c22: APOE, TREM2, TYROBP, LPL, CST7, SPP1, ITGAX, CLEC7A,
AXL, CD9, GPNMB). DAM score = per-cell mean log2 expression.
Per donor x region unit (>=25 cells; 77 units: AnG 43, LEC 34):
pop_intensity (mean score, all cells), dam_fraction (share
above the per-region 90th pct of CTRL-cell scores), homeo_shift
(mean score over non-DAM cells). Spearman vs ADNC ordinal.
Nulls: donor-level ADNC permutation (2,000x; c22 lesson) and 20
size-matched random programmes (NOT expression-matched — the
paper used 1,000 expression-matched; stated limit).

## Iteration 1 results (2026-12-21, verified from results file)
- pop_intensity rho +0.210; dam_fraction rho +0.337;
  homeo_shift rho +0.088. The paper's ordering (intensity >
  fraction) is REVERSED on this two-region subset.
- pop_intensity does NOT clear the donor-permutation null
  (p95 0.235; p = 0.131) nor the random-programme p95 (0.379).
- Random programmes themselves average rho +0.193 for
  pop_intensity — raw mean-expression scores track ADNC
  generically in this data, a confound warning for any
  programme-intensity readout built this way (library /
  composition structure is the first suspect).
- Oaxaca decomposition (High vs Not AD/Low): total +0.166;
  fraction part +0.108, shift part +0.054 -> shift share 32%,
  vs the paper's ~52-58% across all 10 regions.

## Reading
NOT a refutation: the paper's claim is over 10 regions, 236k
nuclei, their programme scoring; ours is 2 regions, 77 units,
raw-mean scoring, house gene set. It IS a failure of the cheap
version of the readout — the version we would actually have
shipped. Iteration 2 (queued, ONE refinement): z-score the
programme against CTRL cells and use expression-matched random
programmes, which prices the generic-tracking confound before
any ordering claim is retested. Loop stays open, honest
partial at iteration 1 of 10.
