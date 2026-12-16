# Cycle 22 — Besta adpitfalls shared-donor audit of the LysoDAM split readout

Source: Besta, Research Square 2026-12-15, doi
10.21203/rs.3.rs-12111718/v1 (preprint). Script:
scripts/c22_besta_clustered_null.py; results:
data/c22_besta_results.json; log: data/c22_besta.log.

## Design
Recompute the cycle-12 LysoDAM per-donor x region couplings
(SEA-AD AnG + LEC, Immune subclass, shipped coupling
definition: per-gene z vs CTRL cells, lyso score vs DAM
score Pearson per donor-region, >=25 cells) by h5py CSR
streaming (no fit). Price the AD-minus-CTRL coupling Delta
under (a) unit-level permutation (the shipped null design)
and (b) donor-clustered permutation (diagnosis permuted at
donor level, regions move together), 2,000 draws each, for
the full DAM coupling and the GPNMB-only arm.

## Iteration 1 results (2026-12-16, verified from the results file)
- Units: 62 donor x region (AnG 35, LEC 27); 35 unique
  donors; 39 AD units / 23 CTRL units (AD count matches the
  shipped run's n_ad_units = 39).
- DAM coupling Delta: **+0.061** recomputed vs +0.049
  shipped. Same sign/order; not byte-equal — the streaming
  loader joins cells by cell_label, the shipped pipeline by
  barcode+sample key. Logged as a plumbing difference, not
  tuned away.
- Unit null: |Delta| p95 0.080, two-sided p 0.145.
  Clustered null: p95 0.074, p 0.108. **The Delta clears
  neither null under either pricing** — consistent with
  cycle 12's verdict (Delta unresolved at this n; shipped
  p95 was 0.059-0.064 against +0.049).
- GPNMB-only coupling Delta: +0.035; unit p95 0.055
  (p 0.20), clustered p95 0.046 (p 0.144). Also unresolved.
- Dependence measure: within-donor cross-region coupling
  correlation r = **-0.03** (27 donors with units in both
  regions). Besta's inflation mechanism needs within-donor
  correlation to bite; for this estimand it is ~absent,
  which is why the clustered null is not wider than the
  unit null here (it is marginally narrower — sampling
  noise between two finite permutation draws).

## Verdict
Adopted as practice with the nuance measured, not assumed:
donor-clustered nulls join the standing design for
donor x region readouts, AND the within-donor cross-region
correlation is reported alongside — clustering is the
honest default, but its cost is estimand-specific. The
LysoDAM disease Delta itself remains unresolved at n=35
donors under every null priced so far; no claim changes.
