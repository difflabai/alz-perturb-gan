# Cosine-similarity disease score — readout conversion (Cycle 19)

Source: Anwer et al., bioRxiv 2026-11-30, doi 10.64898/2026.11.30.770139.
Route: READOUT. Per-cell continuous disease score (cos to AD
reference minus cos to NCI reference); paper: SEA-AD references ->
ROSMAP cells, 51/52 subtypes FDR<0.05, global AUC 0.67; reverse
ROSMAP -> SEA-AD global AUC 0.75, severe donors 0.95; tracks
Braak / plaque / tangle density and cognition.

## Iteration 1 — 2026-12-09 (sanity, donor-split, local LEC)
Script: scripts/c19_cosine_score_sanity.py (chunked streaming;
a dense first attempt OOM-killed on this host — logged).
Design: SEA-AD LEC (182,260 nuclei, 36,601 genes), donors split
stratified by Cognitive Status (seed 0); references = mean log2
expression of train donors' cells (<=1,000 cells/donor); held-out
donor mean score; arms real vs donor-label-shuffled references.
Results (notes/c19_cosine_sanity_results.json):
- real: donor AUC 0.586, Spearman vs CPS_Global +0.299
- shuffled: donor AUC 0.471, Spearman -0.047
- n held-out = 17 donors (7 dementia / 10 no-dementia; LEC
  cognition-labelled subset of the 84-donor cohort)
Verdict: direction correct, clears the shuffle on both metrics;
magnitude below the paper's (they score per-subtype with ComBat
batch correction, cross-cohort; this toy pools subtypes, one
region, no correction). Honest partial, iteration 1 of 10.
Next lever (one change): per-subclass scoring + donor-mean
aggregation per subclass, the paper's actual design.
ParticleGAN use: score generated vs real cells per donor with
this readout — a continuous, quantitative target in the DREAM
(cycle 4) discipline, replacing binary stage classification.
