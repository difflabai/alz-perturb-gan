# Glial clock dissociation audit — cycle 29 (Thumar & Mathys, bioRxiv 2026.12.17.774903)

Paper claim: published Muralidharan glial clocks (astrocyte,
microglia, oligodendrocyte, OPC), applied without retraining
to ROSMAP and SEA-AD, track chronological age across
adulthood (rho 0.63-0.70, Ling et al.) but not within late
life (pooled rho 0.00-0.09 among older donors without
pathologic AD), while age-adjusted clock scores still rise
with AD pathology (+0.64 to +1.00 yr per Braak stage; +1.78
to +3.28 yr with pathologic AD). FKBP5 is named as a gene
contributing to both the adulthood age association and the
late-life Braak association.

Our audit (iteration 1, no ParticleGAN fit; c22-c28 pattern):
we hold NO clock weights, so this tests the dissociation's
precondition, not their clocks. One estimator for both
targets: leave-one-donor-out ridge on donor x subclass
pseudobulk (top-200 donor-variable genes, fold-standardized)
on local SEA-AD AnG + LEC (donors 65-100 yrs, mean 88.5;
subclasses Astrocyte, Immune [microglia/PVM stand-in],
Oligodendrocyte, OPC; units >=25 cells). Null: target-label
permutation (2,000x) on the fixed LOO predictions. FKBP5
arm: donor-mean FKBP5 vs age / CPS_Global / Braak ordinal,
with CPS permutation + 20 expression-decile-matched random
genes. Script: scripts/c29_glial_clock_audit.py; results:
data/c29_glial_clock_results.json; tests:
tests/test_glial_clock_audit.py (4 passed — assertions
encode the AnG structure; the LEC divergence below is the
result, not an assertion).

Results (verified from the results JSON):
- AnG (42-43 donors): dissociation holds in 3 of 4 glial
  subclasses. CPS rho: Astrocyte +0.406 (perm p95 0.296,
  p=0.005), Immune +0.349 (0.300, p=0.024), Oligodendrocyte
  +0.342 (0.310, p=0.025) — all clear the null. Age rho in
  the same subclasses: +0.212 / +0.231 / +0.253, all inside
  their nulls (p95 ~0.29-0.31). OPC is the exception both
  ways: age +0.410 clears its null (p=0.009), CPS +0.048
  (p=0.753).
- LEC (34 donors): dissociation does NOT hold cleanly.
  Immune carries both signals strongly (age +0.583, CPS
  +0.601, both clear their nulls); Astrocyte age +0.423
  clears its null while CPS +0.264 does not; Oligodendrocyte
  CPS +0.336 sits at its null boundary (p=0.052) with age
  +0.322 inside; OPC null on both (age +0.161, CPS -0.079).
- FKBP5: CPS rho positive in 7 of 8 region x subclass arms
  (AnG +0.071/+0.281/+0.386/+0.159; LEC +0.269/+0.202/
  +0.136/-0.236 [LEC OPC the exception]); Braak rho tracks
  CPS (AnG mean +0.228). Only AnG Oligodendrocyte FKBP5
  clears both nulls (0.386 vs perm p95 0.310, p=0.014;
  random-gene p95 0.316); AnG Immune sits at the permutation
  boundary (0.281 vs 0.286, p=0.058); LEC Astrocyte clears
  the random-gene null only (0.269 vs 0.247).

Verdict: iteration 1, honest partial, region-dependent. The
paper's core caution — in late-life glial profiles, an
age-trained score reads pathology, not calendar age — is
supported as a precondition in AnG (3/4 subclasses) and
fails as a blanket statement in LEC, where chronological-age
signal is genuinely present (Astrocyte, Immune). FKBP5's
pathology direction is consistent but underpowered except
in AnG oligodendrocytes. Standing discipline adopted: any
"biological age" / deviation readout in this watch is
reported per region x subclass with an age arm alongside
the pathology arm, never as a pooled clock claim. Loop
open at iteration 1 of 10; the remaining lever is the
actual Muralidharan weights (not in hand) or a ROSMAP-class
second cohort (gated) — neither is a local refinement.
PR: NOT opened — the local clone still has no git remote
configured (standing gate, unchanged).
