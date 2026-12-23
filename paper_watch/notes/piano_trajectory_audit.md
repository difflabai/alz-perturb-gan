# Cycle 25 — PIANO trajectory audit

Source: Wang, Cardenas, Nieto-Caballero et al., Cell Reports
Methods 6:101661, issue dated 2026-12-21, doi
10.1016/j.crmeth.2026.101661 (peer-reviewed; bioRxiv preprint
2026-08-06, doi 10.64898/2026.08.06.743394). Script:
scripts/c25_piano_trajectory_audit.py; results:
data/c25_piano_trajectory_results.json; test:
tests/test_piano_trajectory_audit.py.

## Design
PIANO (probabilistic autoencoder, rival family — mined, not
adopted) GENERATES expression across the SEA-AD continuous
pseudo-progression score (CPS) on SEA-AD MTG snRNA + MERFISH.
Its supplement (Figure S5) reports two named generated
trajectories: (a) MME expression in SST supertypes decreases
across CPS; (b) APP expression across CPS increases in the
L2-specific supertypes L2/3 IT_1 / L2/3 IT_6 and decreases in
the L3-specific supertypes L2/3 IT_10 / L2/3 IT_13.

Our check is measured expression, cross-region: local SEA-AD
AnG (LEC excluded — allocortical, no L2/3 layering), per donor
unit (>=25 cells in group), mean log2 of APP in the L2 group
and the L3 group and of MME in the Sst subclass, Spearman vs
donor CPS_Global. Nulls: donor-level CPS permutation (2,000x)
and 20 random genes matched to APP/MME on mean-expression
decile within the audited cells, same pipeline.

## Iteration 1 results (2026-12-23, verified from the results file)
pytest: 4 passed, 1 failed — assertions unloosened; the
failure is part of the result. Donor units: APP L2 n=43,
APP L3 n=35, MME Sst n=42.
- MME in Sst: rho -0.327 vs CPS — PIANO's direction REPLICATES
  in measured AnG expression; clears the donor-permutation
  null (p95 |rho| 0.297, p=0.028) and the random-gene p95
  (0.260).
- APP in L3 supertypes: rho -0.442 — direction replicates;
  the strongest signal in the audit; clears permutation
  (p95 0.320, p=0.007) and random genes (p95 0.364).
- APP in L2 supertypes: rho -0.164 — PIANO's generated
  INCREASE does NOT replicate; measured APP also falls in
  L2, and the value sits inside the permutation null
  (p=0.30) and below random-gene p95 (0.442).
- The layer split (L2 minus L3 rho = +0.278) survives, but
  as DIFFERENTIAL DECLINE, not an L2 gain: a generated
  trajectory can get a contrast right for the wrong reason.
  Standing readout lesson: score generated trajectories
  per-arm against measured data, never on contrasts alone.

## Reading
Two of PIANO's three named generated trajectories replicate
cross-region in measured expression and clear both nulls; the
third (the L2 APP rise) does not. NOT a refutation of PIANO:
its AD arm is MTG with MERFISH-integrated generation, ours is
AnG donor-mean log2, n=35-43 donors, donor-level CPS_Global.
It IS a failure of the one trajectory a reader would most
likely have quoted (a layer-specific APP increase), found by
the cheapest possible check — the c24 pattern again. Loop
status: iteration 1 of 10, honest partial; iteration 2 (ONE
refinement) queued — MTG is not local, so the queued change
is per-supertype trajectories (all four supertypes separate,
not pooled pairs) on AnG + LEC's Sst arm added for the MME
check. PR: NOT opened — the local clone still has no git
remote configured (standing gate, unchanged); files are in
the local repo ready to push.
