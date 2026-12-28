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

## Iteration 2 results (2026-12-28, cycle 27; verified from
data/c27_dam_iter2_results.json)
Script: scripts/c27_dam_iter2.py; test:
tests/test_dam_iter2.py (3 passed, 1 failed — assertions
unloosened). ONE refinement as queued: CTRL-referenced
z-scored programme (per-gene mean/sd from CTRL immune cells,
per region) + expression-matched random programmes (each DAM
gene replaced by a random gene from the same immune-cell
mean-expression decile, 20 programmes, same pipeline).
- Pooled (77 units): pop_intensity rho +0.079 (perm p95_abs
  0.148, p=0.279; expression-matched random p95_abs 0.277) —
  clears neither null. dam_fraction rho -0.064 (sign flips
  vs iteration 1's +0.337). homeo_shift rho +0.115.
- The paper's ordering (intensity > fraction) now holds
  nominally (+0.079 > -0.064), at magnitudes inside the nulls.
- The confound was real and priced: expression-matched
  random programmes now average rho +0.026 for pop_intensity
  (iteration 1's size-matched randoms: +0.193). Most of
  iteration 1's raw association was generic mean-expression
  structure, not DAM-specific signal.
- Decomposition (z scale, High vs CTRL): total +0.057;
  fraction part -0.004, shift part +0.061 (shift share ~107%)
  — the paper's shift-not-expansion shape, at a magnitude
  inside every null.
Reading: the cheap readout fails in both its raw and its
confound-priced forms on this two-region subset. NOT a
refutation of the paper (10 regions, 236k nuclei, their
scoring). Loop stays open at iteration 2 of 10, honest
partial trending negative; the remaining lever is their
exact programme/cohort (10-region SEA-AD), not a local
refinement — stated plainly, no iteration-3 refinement
queued from local data alone.
