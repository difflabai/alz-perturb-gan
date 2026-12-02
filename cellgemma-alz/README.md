# CellGemma × ALZ lane

Mining Google DeepMind's CellGemma (`google/cellgemma-e4b`, HuggingFace)
for what transfers into this repo's Alzheimer's perturbation program —
and proving each transfer before spending on it. Full record:
[LEDGER.md](LEDGER.md). All work caller-side; the ParticleGAN
formulation is untouched.

## Headline results (2026-12-01)

- **Zero-shot head-to-head (D1): honest negative.** CellGemma exactly as
  published (ungated weights, verbatim prompt contract, shipped k562
  ExpressionDecoder) vs the free leave-one-out mean-shift baseline,
  Pearson Δ on pseudobulk: NeuroKO iAstrocytes 0.607 → 0.358;
  GSE289721 iPSC microglia 0.424 → 0.262. Both pre-registered bars
  failed on both datasets. Predicted-residual ranks correlate ≈ 0 with
  the true residual — the residual injects noise.
- **Oracle decomposition:** with true residual lists, the shipped k562
  decoder adds only +0.02; a decoder trained on the target assay
  reaches 0.701 vs the 0.424 baseline. The two-stage architecture works
  in-distribution; the zero-shot lists are the failure.
- **Measured screen (Phase 2):** 402 measured knockouts scored for
  reversal of donor-level AD signatures (HypoAD microglia; SEA-AD
  astrocytes), permutation nulls + 200× donor bootstraps.
  Microglia mimickers: INPP5D / MS4A6A / RABEP1 loss pushes iPSC
  microglia toward the AD state (z −5.7…−8.7, 100% bootstrap-stable;
  INPP5D exactly 0 in astrocytes). Astrocyte reversal candidates:
  COG3, C1orf159, EED, NEK1, DRG2 (excess +0.09…+0.11). Microglia
  reversal candidate AGFG2 carries single-signature support (flagged
  in the ledger). Reversal does not transfer across cell types
  (astro vs neuron Spearman −0.02). **All candidates are in-silico
  hypotheses for experimental validation, not treatment claims.**
- **Extrapolator probe:** CellGemma predictions for TREM2, APOE, SPI1,
  BIN1, PICALM, CR1 — well-formed lists, no usable signal. Route closed.
- **Residual-embedding PGAN conditioning:** beats its shuffled control
  4/4 but underfits at harness scale (300 steps, raw gene space) —
  bottleneck is the generator training regime, not the embedding.

GPU accounting: total lane draw ≈ 0.98 GPU-h against the ALZ program's
24 h cap (≈ 3.49 h remaining at lane close). Runs executed on the
Framework off-seat; production services untouched.

## Layout

- `LEDGER.md` — the complete lane record (Phase 1 iterations 1–10,
  head-to-head run, Phase 2 iterations 1–10).
- `prototype_meanshift.py` — LOO mean-shift baselines.
- `prep_prompts.py`, `run_generate.py` — CellGemma prompt construction
  (card contract verbatim) and generation.
- `score.py` — head-to-head scoring vs the pre-registered bars,
  including the expression-matched gene-specificity control.
- `p2b_seaad_sig.py`, `p2_signature_screen.py` — AD signature
  construction (HypoAD + SEA-AD).
- `p2c_screen.py` — measured-KO reversal screen with permutation nulls.
- `p2_oracle_pathway.py` — oracle-decoder ceiling + KG-neighborhood audit.
- `p2_bootstrap.py`, `p2_bootstrap_astro.py` — donor-bootstrap
  sign-stability gate for screen candidates.
- `p2_embed_pgan.py` — residual-embedding conditioning test.
- `run/` — results: `scores.json` (head-to-head per-KO),
  `p2_screen_scored.csv` (full screen with nulls/excess/z),
  `outputs*.jsonl` (raw CellGemma generations), signature objects.

Data and model weights are not in this repo: perturbation data lives in
the ALZ program's data directory; CellGemma weights, KG sentences and
decoders come from `google/cellgemma-e4b` on HuggingFace (Apache 2.0).
Derived bulk caches (bulks_*.npz, scoring.npz) are regenerable from the
scripts and were left out.
