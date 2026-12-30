# Separable donor-state audit — cycle 28
# ("The Separable Organization of Molecular Variation in the
# Brain", bioRxiv 10.64898/2026.12.17.774981)

Paper claim: across six major cell types and two modalities,
in 352 healthy donors + the 84-donor SEA-AD multiregion
cohort, any molecular profile of a donor is predictable from
any other profile of the same donor through linear mappings
shared across all donors; the separable model (one donor
state x invariant mappings) captures 72% of total
reproducible molecular variance, with aging/AD differences
carried by the donor state.

Our audit (iteration 1, no fit; RNA only, one cohort,
subclass resolution, 500-gene panel): local SEA-AD AnG + LEC.
Donor x subclass pseudobulk (mean log2, units >=25 cells),
deviation profiles centered per (subclass, gene); coherence =
mean Pearson r between a donor's deviation profile in one
subclass and the SAME donor's in other subclasses, vs a
donor-label permutation null (200x). Script:
scripts/c28_separable_donor_state.py (one seam fixed on our
end: cell counts accumulated with bincount — a fancy-index
+= silently undercounts duplicate keys and zeroed the donor
filter on the first launch). Results:
data/c28_separable_donor_state_results.json; tests:
tests/test_separable_donor_state.py (3 passed).

Results (verified from the results JSON):
- AnG (43 donors, 19 subclasses): coherence **+0.440** vs
  null mean +0.006, null p95 0.078 — clears the null by
  ~5.6x its p95. Donor-mean deviation PC1 carries 66.9% of
  the donor-mean deviation variance; PC1 vs CPS |rho| 0.172
  (weak).
- LEC (34 donors, 12 subclasses): coherence **+0.308** vs
  null mean +0.003, null p95 0.042 — clears by ~7x. PC1
  variance share 56.6%; PC1 vs CPS |rho| 0.033 (nil).

Verdict: iteration 1, the separable STRUCTURE is strongly
consistent with local SEA-AD at subclass resolution in both
regions — donor deviation is largely a shared, low-rank
object, not 19 independent per-subclass shifts. What does
NOT follow: the shared state's leading axis is barely a
pathology axis in either region (CPS |rho| 0.17 / 0.03), so
"the state carries AD" is not what our audit shows — the
state exists and is low-rank; which of its axes is AD (vs
age, sex, technical donor structure — the cycle-4 DREAM
caution applies in full, one cohort, no ATAC) is the open
question. Loop open at iteration 1 of 10; the natural
iteration 2 is a CPS/ADNC-conditioned decomposition of the
donor-state space (does a LATER PC, or a CPS-regressed
component, carry the pathology share the paper's 72%
implies) — queued, not run this cycle.
