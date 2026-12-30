# ACO1 astrocyte check — cycle 28 (Ferreira et al., bioRxiv 2026.12.19.775465)

Paper claim: in SEA-AD multiregion astrocytes (6.0M nuclei, 84
donors, 10 regions, donor-level mixed model vs a region-specific
neuropathology progression score), ACO1 was the only one of 26
citrate transport/metabolism genes passing FDR (beta = -1.06 SD
per score unit, p = 7.0e-5), negative in all ten regions;
within-region significance MTG only (most donors). SLC13A5:
no detectable change.

Our check (iteration 1, no fit; c22-c27 audit pattern): local
SEA-AD AnG + LEC, subclass Astrocyte, donor units >=25 cells,
donor-mean log2 vs CPS_Global / ADNC ordinal; nulls = donor-level
CPS permutation (2,000x) + 20 expression-decile-matched random
genes. Script: scripts/c28_aco1_seaad_check.py; results:
data/c28_aco1_seaad_results.json; tests:
tests/test_aco1_seaad_check.py (4 passed).

Results (verified from the results JSON):
- AnG (24,489 astrocytes, 43 donors): ACO1 rho_CPS **-0.355**
  (perm p95_abs 0.299, perm p = 0.020; random-gene p95_abs
  0.331 — clears both nulls, the random-gene one narrowly),
  rho_ADNC -0.260. SLC13A5 rho_CPS -0.359 (perm p = 0.024) —
  NOT the null the paper's mixed model reports (see below).
  SLC13A3 rho_CPS -0.183 (inside nulls).
- LEC (15,834 astrocytes, 34 donors): ACO1 rho_CPS **-0.289**
  (perm p95_abs 0.327, p = 0.093; random-gene p95_abs 0.293 —
  at the boundary, inside the permutation null), rho_ADNC
  -0.261. Same direction, weaker — the paper's own pattern
  (negative everywhere, powered only in the biggest region).

Verdict: iteration 1, honest partial trending positive. The
ACO1 decline replicates in direction in both local regions and
clears both nulls in AnG; it does not clear them in LEC, and
our cruder statistic (donor-mean Spearman vs CPS, not their
mixed model vs region-specific progression score) cannot
carry the paper's beta. One discrepancy logged plainly: in
AnG our pipeline also sees SLC13A5 declining (-0.359) where
their model sees no change — statistic/region difference or a
real AnG-specific effect; unresolved at this resolution, and
it weakens any "ACO1-specific" reading of our own AnG arm.
Loop open at iteration 1 of 10; the remaining lever is their
exact mixed model / MTG, neither local.
