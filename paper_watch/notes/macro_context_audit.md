# Cycle 23 — Macro context-specificity audit of GSE289721

Source: Li et al., Macro, arXiv:2612.21315v2 (2026-12-15).
Script: scripts/c23_macro_context_audit.py; results:
data/c23_macro_context_results.json; test:
tests/test_macro_context_audit.py.

## Design
GSE289721 assigned object (12,751 cells; 6 CRISPRi targets +
NT; 4 libraries SS001/SS002/AS001/AS002). The library ->
treatment (vehicle vs poly(I:C)) mapping is not stated in the
local record, so libraries are treated as four CONTEXTS
(treatment + experiment + guide-pool confounded, stated
plainly). Per-gene effect = pseudobulk log-CPM(KD) -
log-CPM(NT) within each library (library-matched controls,
cycle-8 discipline). Effect threshold = 95th percentile of
|NT split-half pseudobulk differences| (0.560 log-CPM units),
a noise-derived bar. Split-half ceiling = cosine between
KD-effect vectors computed from disjoint halves of the same
library's cells.

## Iteration 1 results (2026-12-18, verified from the results file)
- Pairs reaching threshold in >= 1 library: 16,215
  (6 targets x detected genes).
- Fraction in exactly 1 of 4 libraries: **0.879** — numerically
  close to Macro's 86.4% single-context fraction (Jurkat/K562),
  but see the caution below: at a p95 noise threshold, chance
  exceedances are single-library by construction, so this
  match is NOT claimed as replication.
- Cross-library effect cosine: mean **+0.014**, median +0.010,
  vs split-half ceiling mean **+0.311** (median 0.264). At
  pseudobulk level the measured KD effect vectors barely agree
  across libraries at all — context (or library noise) dominates
  the full-gene-space effect, far more than in Macro's
  cell-line setting, where a shared signature persists.
- Opposite signs: 879 pairs hit in >= 2 libraries carry both
  signs across libraries = 5.4% of all hit pairs, and ~45% of
  the 1,969 multi-library hit pairs — vs Macro's 0.26%. Given
  the ~0 cross-library cosine, most multi-library threshold
  hits here are consistent with independent noise exceedances
  rather than shared biology with flipped signs; the honest
  summary is that per-library effects in this screen do not
  transfer across libraries in shared gene space (the pertscan
  cycle-21 caveat applies: per-target gene spaces were not
  used here).
- Per-target cross-library cosine: INPP5D highest (+0.090);
  AGFG2/MS4A6A/PVR/RABEP1 ~0. INPP5D is also the target with
  the strongest pertscan margins (cycle 21) — the one target
  whose effect shows any cross-context persistence.

## Verdict
Transfer SUPPORTED as evaluation practice, with a local
sharpening: pooled-library perturbation scores in GSE289721
average over contexts whose effect vectors are ~orthogonal in
shared space. Any future fit on this dataset is library-stratified
or it is scored per-library; a pooled cosine near zero (cycles
6-9) is the expected outcome of the pooling, not only of the
generator. No GAN fit in this audit (expression-only).
