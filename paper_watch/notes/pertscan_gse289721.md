# pertscan-style per-target gene-space detection — GSE289721 (Cycle 21)

Source: Hugi et al., "Perturbation-specific gene prioritization
improves effect detection and representation learning for
heterogeneous CRISPR screens", bioRxiv 2026-12-09 (posted
2026-12-11), doi 10.64898/2026.12.09.772780. Route: EVALUATION.
Claim tested: scoring a perturbation in its own most-discriminative
gene space detects effects more strongly than a shared space,
most clearly for weak/intermediate effects (their 13 screens:
up to 2.2x more effects recovered at 5% FDR).

## Design (scripts/c21_pertscan_gse289721.py; seed 0)
Local GSE289721 assigned object (12,751 cells x 36,601 genes;
6 CRISPRi targets + Non-Targeting; raw counts -> 1e4 scale ->
log1p, streamed via h5py, no full densification).
- Split stratified by (target x library) into halves A/B.
- Half A: regularized Welch d_j per target vs NT; top 50 |d|
  genes = the target's gene space.
- Half B: Delta = L2 distance of target vs NT means in
  (a) per-target 50-gene space, (b) shared all-gene space.
- Null: 200 label permutations in half B -> z, empirical p.
  Deviation from pertscan: genes are NOT re-selected per
  permutation; the split-half design makes selection independent
  of the test half instead (stricter on selection, simpler null).
- Negative control: NT-split pseudo-target through the identical
  pipeline.

## Iteration 1 — 2026-12-14
Attempt 0: NT-split returned z 11.95 / 34.32 — INVALID arm: the
NT test-half split was taken in row order, and row order in the
object is library-grouped, so the "pseudo-target" was a library
contrast (the cycle-8 plate confound, in our own plumbing).
Fixed (random split) and rerun in full; attempt-0 real-target
numbers were unaffected (target vs NT pools span all libraries)
and reproduced exactly on the rerun.

Results (rerun; p floor 0.005 at 200 perms):
| target | z per-target | z shared |
| AGFG2  | 10.61 | 4.84 |
| EED    | 13.11 | 4.89 |
| INPP5D | 47.76 | 36.74 |
| MS4A6A | 35.14 | 15.96 |
| PVR    | 6.04  | 4.15 |
| RABEP1 | 27.60 | 38.50 |
| NT-split | -0.16 (p 0.54) | 2.12 (p 0.035) |

Verdict: pertscan's pattern reproduces on our screen. Per-target
z exceeds shared z in 5/6 targets; the gain concentrates in the
weakest shared-space targets (PVR +46%, AGFG2 +119%, EED +168%
in z) and reverses for the strongest (RABEP1). All 6 targets are
detected in BOTH spaces — this screen's effects are large (cycles
5-9), so the gain is calibrated margin, not detection count. The
per-target null is clean (z -0.16); the shared-space null is
borderline (z 2.12, p 0.035 on a single null arm — noted, not
hidden). pytest: tests/test_pertscan_gse289721.py passes
(calibration + >=4/6 margin assertions).

Adopted practice: perturbation conversions in this watch carry a
per-target gene-space arm alongside the shared-space arms, and
the queued GSE301119 design inherits it (with the PETRO >=2-guide
rule, cycle 16). This is an evaluation result about scoring, not
evidence about the GAN — the GSE289721 generator verdict
(marginal-fit failure, cycles 7-9) is unchanged.
