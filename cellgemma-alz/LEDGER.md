# CellGemma-E4B × ALZ — Combination Lane Ledger

Opened 2026-12-01 (Mikkel's direct order): combine google/cellgemma-e4b with
the ALZ perturbation program (~/workspace/alz-perturb-gan/ +
~/workspace/alz-perturb-papers/). 10 sequential iterations, each logged:
hypothesis, what was done, evidence, verdict, what it changes next.
Charter (from the ALZ paper watch): rival model families are mined for what
transfers, not adopted wholesale.

## Ground rules in force
- PG formulation unchanged, no gradient clip, no extra losses — nothing in
  this lane touches the GAN. All combination designs are caller-side
  (conditioning, readouts, evaluation), exactly as the ALZ harness already
  wraps the unmodified EMPF trainer.
- GPU budget: **4.469 GPU-hours remain of 24** (last accounting in
  alz-perturb-papers/LEDGER.md, cycle-15 / 2026-11-30 sweep header; that
  sweep and all prior ALZ rounds ran CPU, 0 GPU spent since). This lane
  spends **0 GPU** — every iteration is CPU / analysis / inference-design.
  Running total for this lane: 0.000 GPU-h. Cap untouched.
- No external messages, no emails, no spend, nothing published. Framework
  Hy4 seat untouched (production infra).

## What each side actually is (verified 2026-12-01)
**CellGemma-E4B** (HF card read in full today): Gemma 4 E4B, 8B total /
4.5B effective, 42 layers, 16K ctx, +20K gene tokens, Apache 2.0,
non-conversational. Stage 1 predicts a *ranked residual DEG list*
(+GENE/−GENE) relative to a dataset-wide mean-shift prediction supplied
in the prompt; it never predicts the full response. Stage 2
ExpressionDecoders are per-dataset MLPs (input per gene: [is_up, rank,
n_up, n_down, 8-dim task one-hot] + baseline expression at that gene →
scalar delta, ELU-style positivity-preserving activation) for 10 datasets
(tahoe, l1000, emeraldbay, sciplex, nadig/replogle incl. k562, vcc,
norman, parse, dong, tisch). Metric: Pearson Δ on pseudobulk LFC.
Input contract: pseudobulked, protein-coding, library-normalized log1p;
Source: = top-1,000 ranked baseline genes; genetic perturbations are
described by a knowledge-graph sentence (kg_sentences.json), not a bare
symbol; sampling temp 0.7, up to 8,192 new tokens. Card's own warnings:
decoders do not transfer across assays/normalizations — retrain per assay.
No brain/AD data in any training set. Weakest published numbers are
exactly the transfer splits: TISCH cross-study 0.28 (vs 0.53 within),
Tahoe unseen-perturbation 0.56 (vs 0.76 unseen pert/cell), Norman
one-gene-seen 0.49 (vs 0.74 both-seen).

**Our ALZ program** (ledgers + notes read today): conditional ParticleGAN
(unmodified EMPF, 300-step toy fits, 30-PC space) with standing arms —
mean-shift moment baseline, shuffled-condition, control-only resampling,
expression-matched control design (from fmaudit) — and standing evaluation
law: donor/cell is the unit as appropriate, ≥3 seeds, a result must clear
*every* arm, distribution distances are reported against the split-half /
replicate ceiling, quantitative targets preferred over categorical.
The program's dominant empirical fact, replicated across four dataset
classes (GSE289721 iPSC-microglia CRISPRi; NeuroKO iNeurons; NeuroKO
iAstrocytes; Perez-Alcantara BIN1 genotype in microglia):
*perturbation effects are real, large, and almost purely first-moment.*
Mean-shift ED ≈ 0.03 vs toy-PGAN ED ≈ 0.25–0.36 and control-only
resampling ≈ 0.05–0.11; the toy generator's failure is marginal-fit
failure, not conditioning failure (control-condition ED ≈ target ED in
GSE289721; Perez cis-subspace: model shift cosine 0.42–0.64 vs
mean-shift 0.87–0.96 — direction registers, distribution match does not).
Datasets in hand locally: GSE289721 (12,751 guide-assigned cells, 7
targets incl. Non-Targeting), NeuroKO iNeurons (205,028 cells) +
iAstrocytes (195,306 cells, ~250 AD-GWAS KOs, gene symbols as var
names), Perez untreated microglia, SEA-AD, HypoAD microglia.
Blocked and unchanged: panAD (no bulk release), PsychAD (Synapse DUA —
Mikkel/institutional), GNPC (consortium).

---

## Iteration 1 — Formulation transfer: mean-shift + residual vs our target
**Hypothesis:** CellGemma's decomposition (shared mean shift carries the
common response; the learned model predicts only the perturbation-specific
residual) is a better *target design* for ALZ perturbation modeling than
our current one (conditional generator must produce the full response
distribution; scored by raw energy distance to the full target sample).

**What was done:** Desk analysis against our own decomposition results,
which are unusually direct evidence: GSE289721 iteration 3 split the
model's ED into control-condition ED (~0.29–0.31) vs target-condition ED
(~0.34–0.36) — conditioning added only ~0.05 on top of a ~0.30 marginal
gap, while the mean-shift arm sat at ~0.035. NeuroKO (both strata) and
Perez repeat the shape. In LFC/pseudobulk terms our harness's
`mean_shift_prediction` (control + train-estimated shift) *is* CellGemma's
baseline, one level down: theirs is the shift averaged over *all*
perturbations in a dataset (the shared response), ours is the
per-condition shift estimated from train cells of that same condition.
CellGemma's bet is that the per-condition deviation from the dataset-wide
shift is (a) small, (b) learnable, (c) the only part worth a big model's
capacity. Our data agree with (a) in distribution space: after the
first moment, what remains for the toy PGAN to explain is mostly its own
fit noise.

**Evidence:** Our four honest negatives are, read through CellGemma's
lens, four measurements that the residual-after-mean-shift is *not*
where a distribution model's value showed up at toy scale — every
gauntlet was won by the first-moment arm. CellGemma's published margins
say the residual *is* predictable in rank space by a pretrained LM
(e.g. Tahoe unseen-pert 0.56 vs 0.26 baseline Pearson Δ) — a claim about
pseudobulk LFC ranks, not about single-cell distributions.

**Verdict: ADOPT THE DECOMPOSITION AS REPORTING, NOT AS THE MODEL.**
Concretely, and all caller-side (no GAN change): every future ALZ
perturbation gauntlet reports three numbers instead of one — (i) full
ED (current), (ii) ED after removing the per-condition mean shift from
both real and generated samples (the *residual ED*: does the generator
capture anything beyond the first moment?), (iii) shift-direction
cosine (already computed). If (ii) never separates model from shuffled
at production scale either, the honest program-level conclusion is that
our perturbation readouts are first-moment readouts and should be
optimized as such. What does *not* transfer: replacing the PGAN target
with a ranked-residual list — that would throw away the distribution,
which is the program's reason to exist (GENESIS lesson, cycle 2:
predict populations, judge against the replicate ceiling).

**Changes next:** Iteration 2 must therefore ask whether CellGemma can
serve as a *baseline in our metric*, not whether we should become it.

## Iteration 2 — Baseline duty: can CellGemma be the reference to beat?
**Hypothesis:** CellGemma (or its published numbers) can serve as the
reference baseline for ALZ perturbation predictions.

**What was done:** Compared the two evaluation contracts line by line.
CellGemma: pseudobulk LFC vectors, Pearson Δ, splits = unseen
perturbation / mechanism / cell line / donor; baseline = dataset-wide
mean shift. Ours: single-cell samples in PC space, energy distance +
shift cosine, splits = held-out KO / held-out donor; arms = per-condition
mean shift, shuffled, control-only, Gaussian. The published numbers are
**not commensurable** with ours: different objects (pseudobulk mean vs
cell distribution), different genes spaces (protein-coding symbols vs
Ensembl/PC), different baselines (dataset-wide vs per-condition shift —
ours is strictly stronger, since it sees train cells of the target
condition; theirs is the honest zero-shot bar). Quoting "0.56 on Tahoe"
next to our EDs would be a category error of exactly the kind the
Miller et al. calibration brief (cycle 2) warns against.

**Evidence:** The one bridge that exists today: our per-condition
mean-shift arm is an upper bound on what CellGemma's baseline does, and
CellGemma Stage 1's whole claim is beating *its* baseline on the
residual. A fair head-to-head therefore requires running CellGemma on a
dataset both sides can score, and scoring *both* systems in *both*
metrics: Pearson Δ on pseudobulk LFC (theirs) and residual ED +
cosine in PC space (ours, per Iteration 1). Candidate shared datasets
must be (a) in hand, (b) CRISPR perturbations with a clean control,
(c) gene-symbol var names or a verified symbol map. GSE289721 and
NeuroKO qualify (Iteration 6 tests this concretely).

**Verdict: NOT A BASELINE YET — A PROTOCOL.** Published numbers: unusable
as a reference (incommensurable). CellGemma-the-system: usable as a
baseline *only* under the dual-metric protocol above, with its own
mean-shift baseline recomputed leave-one-perturbation-out on our data
(never the shipped `mean_delta_global.json` from another assay — the
card itself says decoders/baselines don't transfer across assays).
Any future claim of the form "we beat CellGemma on AD" that skips the
dual scoring is disallowed by this lane.

**Changes next:** The protocol makes the transfer question empirical:
how big is the residual CellGemma would have to predict on AD data, and
how strong is the (free) mean-shift baseline there? That is Iteration 6's
prototype; Iteration 3 first prices the prior against it.

## Iteration 3 — AD transfer gap: zero brain data, and the TISCH warning
**Hypothesis:** CellGemma's cross-study collapse (TISCH 0.53 within →
0.28 cross-study; baseline 0.05 cross-study, i.e. the shared response
itself barely transfers) predicts weak zero-shot transfer to AD brain
cell types, because *both* terms of its decomposition degrade out of
study: the dataset-wide mean shift is assay/context-specific, and the
residual model has never seen microglia, astrocyte, or neuronal
perturbation biology in training (its CRISPR data are K562/HepG2/
Jurkat/RPE1/HESC; its immune data are PBMC).

**What was done:** Mapped our in-hand datasets onto the split taxonomy
the card uses, to find which one is the honest AD analogue of each
published split. (i) *Unseen perturbation, seen context:* NeuroKO KOs
held out within iAstrocytes/iNeurons — the kindest test; our KOs are
AD-GWAS genes, disjoint from Replogle/Norman essentials, so this also
tests gene-space transfer. (ii) *Unseen context:* train-context =
none available zero-shot; GSE289721 iPSC microglia is a third context
(microglia, but iPSC + poly(I:C) ROS screen, not brain). (iii)
*Cross-study:* GSE289721 vs NeuroKO share target genes (INPP5D,
MS4A-family biology) across different labs/systems — a true AD
cross-study pair, the TISCH-shaped test. Perez adds the genotype axis
CellGemma never models at all (its perturbations are interventions,
not donor genotypes — Perez-style conditioning is out of contract).

**Evidence:** Priors from the card: expect the mean-shift term to do
most of whatever work gets done within a dataset, and expect Stage 1's
residual ranks to degrade most exactly where we care — cross-study,
brain cell types, AD-specific genes (TREM2/APOE-context effects are
context-signed per Perez-Alcantara: the same KO flips sign between
microglia and macrophages; a model trained without either context has
no way to know the sign). Also note pretraining *did* include HCA/
CellxGene brain cells for annotation tasks — cell *identity* is not
unseen; perturbation *response* in brain is.

**Verdict: PLAUSIBLE-BUT-UNPROVEN, WITH A NAMED FALSIFIER.** Zero-shot
CellGemma on AD should be treated as a hypothesis with an expected
Pearson Δ in the TISCH-cross-study band (~0.25–0.35) *if* it transfers
at all — not the 0.5+ in-domain numbers. The falsifier is cheap and is
specified in Iteration 6: if the leave-one-out mean-shift baseline on
GSE289721/NeuroKO already achieves most of the achievable Pearson Δ
(residual share small), CellGemma has little room to add value even if
it transfers perfectly; if the residual share is large, the transfer
question is worth real GPU.

**Changes next:** Iteration 4 looks at the one CellGemma component that
is cheap to copy regardless of transfer: the per-dataset decoder head.

## Iteration 4 — Decoder pattern: dataset-specific heads on a shared backbone
**Hypothesis:** Stage 2's pattern — one shared Stage 1, tiny per-dataset
MLP heads that own all assay-specific calibration — transfers to our
readout design better than our current pattern (one harness, per-test
bespoke readout code).

**What was done:** Read the decoder contract closely. Per gene, the
decoder sees only [direction, rank, n_up, n_down, task one-hot] and the
baseline expression *at that gene*; it outputs a scalar delta with an
activation that guarantees baseline+delta ≥ 0. It is deliberately
gene-agnostic except through baseline expression — all gene identity
lives in Stage 1's ranking. Our analogue today: the harness is shared,
but each conversion re-derives its readout (deficit ranks, deviation
AUROCs, coupling correlations) in test code, and our per-dataset
calibration lives implicitly in prep (PCA basis fit per dataset/seed,
standardization per prep). The SEA-AD loop's iteration-8 lesson — the
null itself had to be redesigned per readout (type-permutation, not
label-shuffle) — is the cost of bespoke readouts: each new readout
reinvents its controls.

**Evidence:** The decoder pattern's strength is the *contract*, not the
MLP: a fixed, tiny feature set + a positivity constraint + an explicit
"retrain per assay, don't transfer" rule. Its weakness for us: it
collapses a distribution to a per-gene scalar — fine for LFC
reconstruction, useless for distribution readouts (deficits, coupling),
which are the ALZ program's actual products.

**Verdict: TRANSFER THE CONTRACT, NOT THE HEAD.** Adopt as standing
practice: every ALZ readout gets (i) a fixed declared feature/inputs
list, (ii) its null named in the same document (the Iteration-1
residual-ED reporting is the first instance), (iii) an explicit
per-dataset recalibration step that is *fit on train donors/cells
only* — our prep already does this for PCA; the rule generalizes it to
readout thresholds. Do not adopt per-dataset learned heads for PGAN
readouts: at our donor counts (13 HypoAD, 11 resilient SEA-AD) a
learned head is a variance machine; the HypoAD ensemble result
(fit-variance fixes fail when donor-variance binds) is the evidence.

**Changes next:** With the contract idea banked, Iteration 5 designs
the actual hybrid in the direction the evidence favors.

## Iteration 5 — Hybrid A: CellGemma residual ranks → ParticleGAN
**Hypothesis:** CellGemma's ranked residual DEG list can serve the PGAN
side as (a) an input feature, (b) a conditioning signal, or (c) an
evaluation readout.

**What was done:** Scored all three against the harness as it exists.
(a) *Feature:* our models live in 30-PC space over the top-variance
genes; a ranked ±gene list would enter as a gene-space mask/weighting —
but PC space has already mixed gene identity; injecting ranks requires
gene-space modeling the toy harness doesn't do. Weak fit. (b)
*Conditioning:* PGAN conditions are caller-side one-hots (KO identity);
a residual-rank embedding (e.g. mean-pooled gene-token embedding of the
predicted residual list for KO X) would let one generator interpolate
across KOs instead of memorizing per-KO shifts — genuinely new
capability (zero-shot KO generalization is something our per-condition
fits structurally cannot do: an unseen KO has no one-hot and no train
cells). This is the only hybrid direction that gives the GAN something
it lacks. (c) *Readout:* score generated samples by whether their
pseudobulk LFC ranks agree with CellGemma's predicted residual ranks
for the same KO — a cross-model agreement readout. Cheap, but agreement
between two models is not evidence against ground truth; usable only
as a triage signal (flag KOs where models disagree for human review),
never as a score. 

**Evidence:** Our Perez cis result is the caution for (b): conditioning
registered directionally (cos 0.42–0.64) even where distribution match
failed — a richer condition embedding plausibly strengthens exactly the
part that already works. The fmaudit warning applies to (c): most
in-silico KO signal is baseline-expression artifact unless an
expression-matched control says otherwise (Iteration 8 designs that
control for CellGemma outputs specifically).

**Verdict: (b) IS THE HYBRID WORTH SPECIFYING; (a) NO; (c) TRIAGE ONLY.**
Design (caller-side, GAN untouched): condition vector = one-hot(KO)
replaced/concatenated with a frozen embedding of the KO's CellGemma
residual-rank list (rank-weighted sum of gene embeddings, or simply
the signed rank vector projected to 32 dims over the prep's gene set).
Held-out-KO evaluation becomes possible for the first time in the
program: train on KOs with CellGemma predictions, test on a KO whose
*only* input is its predicted residual list. Success bar (pre-registered
here): on held-out KOs, hybrid shift cosine > shuffled-embedding arm
and > 0 (the no-information value), across 3 seeds, on NeuroKO
astrocytes (the completed, cleanest stratum). It does not need to beat
mean-shift on seen KOs — that is not its claim.

**Changes next:** Iteration 6 tests the precondition for everything
above: that AD data can be put into CellGemma's contract at all, and
how much residual there is to predict.

## Iteration 7 — Hybrid B (reverse): PGAN samples scored in CellGemma's metric
**Hypothesis:** Scoring our existing fits in CellGemma's metric
(Pearson Δ on pseudobulk LFC) changes some of our negative verdicts —
i.e., part of our "model fails" story is metric choice (the Miller
calibration warning), not model failure.

**What was done:** Desk-checked against stored results rather than
re-running fits (0 GPU, minimal CPU): our stored gauntlets already
contain the ingredients — shift cosines are Pearson-Δ's close cousin
(cosine on mean shifts vs correlation on LFC deltas; they differ by
centering/scaling per gene). Where cosine was ~0 and ED failed
(NeuroKO, GSE289721), Pearson Δ would also be ~0 — no resurrection
there. Where cosine was real (Perez cis 0.42–0.64; SEA-AD readout
ρ ~0.5), Pearson Δ on the same shifts would be positive and would read
as "moderate predictive signal" in CellGemma's reporting culture —
while our verdict (correctly, for a *distribution* claim) stayed
negative because ED lost to control-only resampling.

**Evidence:** CellGemma's own baseline numbers make the same point
from the other side: a mean-shift baseline scoring Pearson Δ 0.26–0.59
is a *good* baseline in their tables and a *devastating* one in ours
(ED 0.03 vs model 0.30). Both are true; they are answers about
different objects (mean LFC vs cell distribution).

**Verdict: ADOPT DUAL REPORTING PERMANENTLY; EXPECT NO VERDICT FLIPS.**
Every future ALZ perturbation result reports Pearson Δ (pseudobulk)
*alongside* ED/cosine, labeled with which claim each supports:
Pearson Δ for "the mean response is predicted," ED-vs-ceiling for
"the distribution is modeled." This also makes our numbers legible to
the CellGemma literature without borrowing its conclusions.

**Changes next:** Iteration 8 hardens the one evaluation gap both
cultures share: gene-specificity of predicted KO effects.

## Iteration 8 — The fmaudit control, applied to CellGemma residuals
**Hypothesis:** A material fraction of CellGemma's apparent residual
accuracy on any new dataset would be expression-matched artifact
(where a gene is expressed) rather than gene-specific knowledge —
the fmaudit result (only 12–35% of FM in-silico KO effects
gene-specific) should be assumed to apply until measured otherwise.

**What was done:** Designed the control for ranked-residual outputs
specifically (our existing expression-matched arm was built for
distribution shifts): for a target KO of gene G, construct a matched
control KO of gene G′ with similar baseline expression level and
variance in the same cell type; compare CellGemma's residual list for
G against the true residual for G *and* for G′. Gene-specific fraction
= share of G's true top-residual genes predicted for G but not for G′
(symmetric difference form), reported per KO, median over KOs. On our
data this is computable without CellGemma at all for the *baseline*
side (how confusable are AD KOs by expression alone?) — and with
CellGemma it becomes the acceptance test for any zero-shot claim.

**Evidence:** fmaudit (cycle 1 brief, peer design, public package);
our own LL loop is the local echo — a real, stable association that
turned out to be entirely mean-shift once the right control arm ran.
The pattern "impressive first number, control eats it" is this
program's most repeated lesson (SEA-AD iteration 7's broken shuffle
null is the same lesson from the null side).

**Verdict: STANDING REQUIREMENT.** No CellGemma-on-AD number enters a
report from this program without (i) the leave-one-out mean-shift
baseline beside it, (ii) the expression-matched control, (iii) the
gene-specific fraction. This is the ALZ watch's charter applied to the
new rival: mined, not adopted — and not believed past its controls.

**Changes next:** Iteration 9 specifies the one piece of CellGemma
infrastructure an AD deployment genuinely needs and doesn't have: an
AD ExpressionDecoder.

## Iteration 9 — An AD ExpressionDecoder: what it would actually take
**Hypothesis:** Training a Stage-2 decoder for an AD dataset is a
small, CPU-feasible job (the decoder is a per-gene scalar MLP), and
GSE289721 is the right first assay for it.

**What was done:** Specified from the card's reference code. Inputs per
(gene, prediction): Stage-1-style residual features [is_up, rank,
n_up, n_down, 8-dim task one-hot] + baseline expression; target: true
delta at that gene (perturbed pseudobulk − control pseudobulk, in the
dataset's own normalization). Training pairs come from pseudobulks we
already know how to build (Iteration 6 builds them). The catch is
Stage 1: without running CellGemma itself, there are no predicted
residual lists to train against — the honest bootstrap is to train the
decoder on *oracle* residual lists (true top-DEGs per KO, residualized
against the leave-one-out mean shift), which upper-bounds decoder
quality and validates the pipeline end-to-end; the decoder is then
re-pointed at real CellGemma lists unchanged when GPU inference happens.
GSE289721 over NeuroKO for v1: 7 targets only, but a single clean
control, one library structure, and it is the dataset whose prep the
program has already debugged end-to-end; NeuroKO (250 KOs × 2 cell
types) is the scale-up the moment v1 works. Also recorded: a decoder
trained this way is *ours*, assay-locked by design — the card's
no-transfer warning becomes a feature (it cannot silently be reused
on SEA-AD/HypoAD, which are observational, not perturbation, data —
CellGemma's contract does not cover disease-vs-control "perturbations"
at all, and this lane does not pretend otherwise).

**Evidence:** Decoder parameter count is trivial (input ~13 dims,
hidden widths from the shipped configs); the reference implementation
is ~60 lines. The real cost driver is Stage-1 inference (8B model,
8,192-token generations per (cell-context × perturbation)) — a GPU
line item, priced in Iteration 10.

**Verdict: FEASIBLE, SEQUENCED AFTER STAGE-1 ACCESS.** Oracle-decoder
v1 is buildable today on CPU; it is only worth building as part of the
run-for-real package in Iteration 10, not as a standalone artifact.

**Changes next:** Iteration 6's numbers land here — prototype first,
then the ranking and the run-for-real spec close the lane.

## Iteration 6 — Feasibility prototype: AD data in CellGemma's contract (CPU, run)
**Hypothesis:** AD perturbation data we hold can be put into CellGemma's
evaluation contract (pseudobulk → leave-one-perturbation-out mean-shift
baseline → Pearson Δ + residual share), and the residual share is large
enough that a residual model has something real to predict.

**What was done:** `prototype_meanshift.py` (this folder; results in
`gse289721_meanshift.json`, `neuroko_astro_meanshift.json`). Pseudobulked
per target (library-size norm ×1e4, log1p, per the card), baseline =
mean delta over all *other* perturbations (the honest LOO analogue of
the shipped `mean_delta_global.json`), scored per held-out target.
GSE289721: all 6 non-control targets. NeuroKO iAstrocytes: INT control +
11 KOs (the astro prep's named set). Also built a verbatim `Source:`
block from the NeuroKO INT pseudobulk — var names are gene symbols, so
the prompt contract is satisfiable as-is (top genes MALAT1, ACTB,
RPLP1, MT-CO2, … — a sane astrocyte pseudobulk). GSE289721 var names
are Ensembl IDs: it needs a symbol-mapping prep step (feature_ref4 is
in hand) before any Stage-1 prompt exists. No weights downloaded, no
GPU, ~6 CPU-minutes total.

**Evidence (measured today):**
- *NeuroKO iAstrocytes:* LOO mean-shift baseline Pearson Δ per KO:
  PLEKHA1 0.858, SLC2A4RG 0.777, GLCCI1 0.758, MAMSTR 0.756, CD55 0.741,
  PLD3 0.687, CCDC6 0.479, CREB5 0.474, FOXF1 0.413, RIN3 0.402,
  APP 0.333 — **mean 0.607**. Residual share (‖true − baseline‖ /
  ‖true‖ in LFC space): **mean 0.845**, range 0.578 (PLEKHA1) to 1.209
  (FOXF1; >1 means the global shift points partly *wrong* for that KO).
- *GSE289721 iPSC microglia:* baseline Pearson Δ: RABEP1 0.771,
  MS4A6A 0.723, INPP5D 0.559, PVR 0.488, EED 0.196, AGFG2 **−0.191** —
  **mean 0.424**; residual share mean 1.03 (range 0.70–1.59). Caveats:
  pseudobulks pool vehicle + poly(I:C) libraries (the "shared response"
  is partly the poly(I:C) response — the iteration-3 readout lesson
  from the GSE loop itself), and a 5-target LOO mean is a noisy global
  shift. Directionally valid, numerically soft.

**Verdict: FEASIBLE, AND THE FALSIFIER FROM ITERATION 3 RESOLVES
TOWARD "ROOM EXISTS."** Two facts now stand on AD data, not priors:
(1) the free mean-shift baseline is *strong* in Pearson-Δ terms on
NeuroKO astrocytes (0.607 — at the top of CellGemma's published
baseline range 0.26–0.59) — CellGemma zero-shot would have to beat a
real bar, exactly as Iteration 2's protocol demands; (2) the residual
is *not* small — ~85% of the true LFC norm survives the global shift
on NeuroKO, ~100% on GSE289721 — so there is perturbation-specific
signal worth a model's capacity, in direct contrast to our PC-space
distribution results where the first moment ate everything. The two
statements reconcile: Pearson Δ rewards getting the mean's *direction*
right across 36K genes; ED punishes everything else. AD perturbation
biology has a large, gene-specific residual component at pseudobulk
level. Whether CellGemma's *ranked* residual captures it in brain
cells remains the open empirical question — but it is now a question
with headroom, not a hope.

**Changes next:** Iteration 10 ranks everything and prices the real
run: Stage-1 inference on NeuroKO (both strata) + GSE289721, scored
dual-metric under Iterations 2/7/8's controls.

## Iteration 10 — Ranking, the run-for-real spec, and Mikkel's decisions
**The combinations, ranked by (evidence × leverage) / cost:**

1. **Dual-metric evaluation + residual reporting (Iterations 1 + 7).**
   Adopt now, zero cost, no GPU: every ALZ gauntlet reports Pearson Δ
   (pseudobulk) and residual-ED alongside ED/cosine. This is the
   CellGemma combination with the highest certainty of value — it
   changes what our negatives *mean* and makes our numbers legible
   against the foundation-model literature.
2. **CellGemma zero-shot head-to-head on NeuroKO + GSE289721
   (Iterations 2 + 3 + 6).** The flagship experiment. Preconditions
   all verified: data in hand, prompts constructible (NeuroKO
   natively; GSE289721 after symbol mapping), baseline precomputed
   (0.607 / 0.424), residual headroom measured (0.85 / 1.03),
   controls designed (Iteration 8). This is the only combination that
   answers the actual question — does a perturbation foundation model
   transfer to AD brain cells?
3. **Residual-embedding conditioning for held-out-KO PGAN
   (Iteration 5b).** The only design that gives the GAN a new
   capability (zero-shot KO generalization). Depends on #2's Stage-1
   outputs; pre-registered bar already logged.
4. **Readout-contract discipline (Iteration 4).** Adopt as practice:
   declared inputs, named null, train-only recalibration per readout.
   Cheap, already half in force.
5. **AD ExpressionDecoder, oracle-trained v1 on GSE289721
   (Iteration 9).** Real but downstream: only worth building attached
   to #2, to turn Stage-1 rank lists into LFC vectors in our assay.
6. **Explicitly rejected:** CellGemma published numbers as a baseline
   (incommensurable, Iteration 2); ranked-residual as a *replacement*
   PGAN target (discards the distribution, Iteration 1); CellGemma
   agreement as a score (triage only, Iteration 5c); any use on
   observational disease-vs-control data — SEA-AD/HypoAD are outside
   its contract entirely.

**Run-for-real spec for #2 (what it would take):**
- *Scope:* Stage-1 inference only. Prompts: one per (context × held-out
  perturbation): NeuroKO iAstrocytes 11 KOs + iNeurons matched set,
  GSE289721 6 targets (after Ensembl→symbol mapping via feature_ref4).
  Perturbation text from the repo's `kg_sentences.json` (verified
  present; repo ungated, Apache 2.0). Sampling per card: temp 0.7,
  ≤8,192 new tokens, exact prompt template.
- *Venue:* Framework (E4B bf16 ≈ 16 GB weights — fits easily) in a
  window that does not touch the Hy4/Maya seat, or a rented GPU.
  **Not this VM** (no GPU; CPU inference of an 8B at 8K-token
  generations is not a serious option).
- *GPU estimate:* ~35 generations of ≤8K tokens ≈ well under 1 GPU-h
  at Strix-Halo-class throughput; budgeted at **1.0 GPU-h of the
  remaining 4.469** to be safe, leaving 3.469. Scoring (Pearson Δ,
  residual ranks, expression-matched control, gene-specific fraction)
  is CPU, using Iteration 6's saved baselines.
- *Success bars (pre-registered):* CellGemma Pearson Δ beats the LOO
  mean-shift baseline (0.607 NeuroKO-astro / 0.424 GSE289721) by
  ≥ +0.05 mean over held-out perturbations, *and* median gene-specific
  fraction (Iteration 8) ≥ 0.35. Anything less is logged as an honest
  negative with the TISCH-cross-study comparison stated.
- *Then, if it clears:* #3 (residual-embedding conditioning) and #5
  (decoder re-pointed from oracle to real lists) become the follow-on
  lane, each with its own bars already logged above.

**Decisions that are Mikkel's (named, per the lane order):**
- **D1:** GPU spend of ~1.0 h from the remaining 4.469 ALZ budget for
  the #2 head-to-head, and its venue (Framework off-seat window vs
  rental). The ALZ lane's own saturation run also draws on this cap —
  the two must not silently share it.
- **D2:** Whether #2 runs before or after the outstanding ALZ Cycles
  B/C work that the same budget was reserved for.
- No other decisions: combinations 1 and 4 are practice changes inside
  the existing charter and are adopted by this ledger.

**Lane close:** 10/10 iterations complete. GPU spent: 0.000 h (cap
intact at 4.469 h). All claims above trace to the card (read
2026-12-01), the ALZ ledgers/notes (read 2026-12-01), or measurements
run today and saved beside this ledger.

---

# Head-to-head RUN — 2026-12-01 (D1 executed; Mikkel's go 11:48 MT)

Venue: Framework off-seat (glide-venv torch 2.12 ROCm; weights 15 GB in
the APU pool alongside Maya — seat verified healthy before/after, never
touched). Method: Google's artifacts as published — ungated weights,
prompt contract verbatim (preamble, KG sentences from the repo's
kg_sentences.json, top-1,000 Source / Mean Global), temp 0.7 sampling,
Stage-2 reconstruction with the shipped **k562** ExpressionDecoder
(closest shipped CRISPR decoder; cross-assay caveat logged — and see
the decoder-free check below, which does not depend on it). Mean-shift
in each prompt = our LOO global delta (their method, our split).
Deviations, all logged: max_new_tokens 768 (run 1 at 2,048 showed the
model does not self-terminate — CCDC6 produced 512 up + 512 down genes
and was still going; the cap binds list length, and CCDC6's full-length
list is scored as-is); seed fixed at 0 (card does not fix one);
one sample per case (the system as published is a sampler — its
variance is part of the measurement).

**GPU accounting:** run 2 (16 cases) exact: load 29 s + gen 1,683 s =
1,713 s. Run 1: load 35 s + CCDC6 449 s confirmed, plus one killed
partial case (≤ ~600 s). **Total draw ≈ 0.78 GPU-h worst case against
the 1.0 h authorization. ALZ cap: 4.469 − 0.78 ≈ 3.69 h remaining.**

## Results — BOTH BARS FAILED on BOTH datasets (honest negative)
Pre-registered bars: mean Pearson Δ ≥ baseline + 0.05 AND median
gene-specific fraction ≥ 0.35.

**NeuroKO iAstrocytes (11 KOs): baseline 0.607 → CellGemma 0.358
(Δ −0.249).** Median gene-specific fraction 0.571 (bar passed) — but
on 0–14 correct of the top-50 true-residual genes per KO (median ~4):
the few hits are specific; recall is very low. Per-KO CellGemma Δ:
GLCCI1 0.755, CD55 0.730, SLC2A4RG 0.396, PLEKHA1 0.377, MAMSTR 0.367,
PLD3 0.325, CCDC6 0.207, CREB5 0.210, FOXF1 0.207, RIN3 0.191,
APP 0.176 — every KO at or below its own baseline.
**GSE289721 microglia (6 targets): baseline 0.424 → CellGemma 0.262
(Δ −0.163); median gene-specific fraction 0.200 (both bars failed).**

## Mechanism evidence (why it failed — the gleanings)
1. **The failure is in Stage 1's residual knowledge, not the decoder.**
   Decoder-free check: correlation between the predicted signed-rank
   vector and the true residual ≈ 0 for nearly every case (range
   −0.10…+0.21; best = CCDC6 0.212 on a 1,004-gene list). Adding the
   predicted residual to the baseline therefore injects noise, and
   baseline + noise < baseline — exactly the observed Δ pattern.
2. **Where CellGemma "did no harm," it abstained.** GLCCI1 (6 genes),
   CD55 (7), PVR (2), EED (16) emitted near-empty lists; their
   CellGemma Δ ≈ baseline Δ to the third decimal — the pipeline fell
   back to the mean shift. The full-length lists are where the damage
   happens.
3. **Format instability zero-shot in unseen context:** CREB5 emitted
   11 up / 231 down; AGFG2, EED, PVR up-only. At the card's own
   sampling settings, output shape varies wildly by case.
4. **FOXF1, the case the global shift gets wrong (residual share
   1.21):** CellGemma did not rescue it (0.413 → 0.207, rank-corr
   0.065). The residual model fails hardest exactly where a residual
   model is most needed.
5. **What little signal exists is specific but sparse** (NeuroKO GSF
   median 0.57 at ~4/50 recall): consistent with a model that knows
   some real biology about some of these genes but cannot rank an
   AD-context residual.

**Verdict:** zero-shot CellGemma, used exactly as published, does not
transfer to AD brain-cell perturbations. Its own mean-shift baseline —
computed from our data — beats the full system on both AD datasets.
This is the TISCH cross-study collapse (0.53 → 0.28) reproduced in a
new modality of transfer: unseen *tissue*, not just unseen study.

**Implication for combination #3 (Phase 1 form):** conditioning a PGAN
on CellGemma's residual lists would condition on ≈noise for AD KOs.
Phase 2 pivots the embedding source to *measured* residuals (below).

Full per-case table: run/scores.json. Outputs: run/outputs.jsonl.

---
# Phase 2 — 2026-12-01 (Mikkel's directive 11:53 MT: new combinations,
# headlines, close the prediction → understanding → candidate loop;
# training authorized; language discipline: in-silico candidate
# perturbations predicted to reverse a signature — never treatment claims)

## Phase 2 iterations 1–10 — results (2026-12-01)

**P2-1 Signatures (CPU).** HypoAD microglia: AD vs CTL donor-level
pseudobulk LFC, 6 AD / 7 CTL donors, ‖sig‖ 8.80. SEA-AD (AnG) astrocyte
and Immune signatures: ADNC High (23 donors) vs Not AD (4 donors) —
control side thin; every SEA-AD claim below is bootstrap-checked
against exactly this weakness. Gene spaces aligned positionally
(36,591/36,601 verified Ensembl↔symbol agreement; SEA-AD var is
Ensembl, an all-zero first screen run caught this).

**P2-2/3 Measured screen + controls (CPU).** 402 measured KOs scored by
reversal cosine vs each signature (top-2,000 signature genes), each
with a 200-permutation null; reported as excess-over-null + z.
Astrocytes vs SEA-AD astro signature — top reversers: COG3 +0.109
(z 6.4), C1orf159 +0.110 (z 6.3), EED +0.100 (z 5.0), NEK1 +0.098
(z 5.4), DRG2 +0.094 (z 5.3). Microglia (GSE) vs HypoAD signature —
AGFG2 reversal +0.151 (z 6.8); INPP5D −0.178 (z −8.7), RABEP1 −0.164
(z −8.0), MS4A6A −0.117 (z −5.7) are MIMICKERS: their loss pushes
iPSC microglia toward the postmortem AD microglia state.
**P2-9 bootstrap gate (run early because it decides what is a
candidate):** 200 donor bootstraps of each signature — AGFG2,
INPP5D, RABEP1, MS4A6A and all five astrocyte reversers are 99–100%
sign-stable (astro excess medians +0.086…+0.098). PVR, EED-microglia,
SLC9A8 and astrocyte-INPP5D (+0.002, 56%) do not survive. Caveat kept:
AGFG2 does not replicate against the SEA-AD Immune signature
(excess +0.002) — the two microglia signatures disagree there;
HypoAD is the donor-balanced one (6v7 vs 23v4).

**P2-4 Oracle decoder (CPU).** With TRUE residual lists on GSE289721:
shipped k562 decoder lifts mean Pearson only 0.424 → 0.447; a decoder
trained on the target assay (LOO over the other five targets) reaches
**0.701**. The two-stage architecture works on AD microglia when both
stages are in-distribution; list quality is the dominant failure,
decoder transfer a real but secondary one. This prices combination
#1's AD ExpressionDecoder: worth ≈ +0.25 Pearson if lists were right.

**P2-5 KG-neighborhood audit (CPU).** CellGemma's predicted lists hit
the KG functional neighborhoods of the true residual's top genes at
0.155 vs 0.120 expression-matched null — weak but real pathway-level
signal (INPP5D 0.43 vs 0.11; APP 0.24 vs 0.13) inside lists whose
gene ranks are ≈uncorrelated with truth. The knowledge is present at
neighborhood granularity, unusable at ranked-gene granularity.

**P2-6 Extrapolator probe (GPU 708 s ≈ 0.20 h).** CellGemma predictions
for six unmeasured AD-gene KOs in astrocyte context (TREM2, APOE,
SPI1, BIN1, PICALM, CR1): all well-formed (192 up / 192 down), all
reversal cosines ≈ 0.019 = the LOO baseline's own alignment; list-only
cosines −0.04…+0.05. **No usable signal — no candidate ranking from
this route.** Phase 2 GPU total ≈ 0.98 h; **ALZ cap remaining ≈
3.49 h** (D2, sequencing vs ALZ Cycles B/C, still Mikkel's call).

**P2-7 Residual-embedding PGAN (CPU, harness, PG formulation
untouched).** Held-out FOXF1 and APP, NeuroKO astrocytes, 300 steps,
2 seeds. Embedding-conditioned (PCA of measured train-KO LFCs) beats
its shuffled-embedding control in 4/4 comparisons (ED and bulk
Pearson) — the conditioning signal is real — but loses to the
degenerate untrained one-hot (bulk Pearson 0.39–0.44 vs 0.54–0.58),
and every arm's shift cosine ≈ 0: at 300 steps in raw 2,000-gene
space the generator does not form the conditional shift at all.
Bottleneck = generator training regime, not the embedding. A fair
test needs PC space + longer training (Phase 3 decision, not fudged).

**P2-8 Cross-context concordance (CPU).** Astrocyte vs neuron reversal
excess over the same signature, 188 shared KOs: Spearman −0.016.
Reversal is entirely context-specific; neuron excesses run larger,
tracking perturbation strength rather than reversal biology. There is
no generic reversal-KO list — candidates are per-cell-type claims.

**P2-9 Validation design (for the surviving candidates).** (1) Done
here: donor-bootstrap sign stability (above). (2) Orthogonal local
check available: INPP5D is a Perez-panel gene — test whether Perez
INPP5D-variant microglia-like cells sit toward the AD signature, an
independent-genetics replication of the mimicry claim. (3) Prospective:
CRISPR knockdown of COG3/C1orf159/EED/NEK1/DRG2 in iAstrocytes and
AGFG2 in iPSC microglia with signature-score as the primary readout
(pre-registered: excess ≥ +0.05 vs matched non-targeting controls),
plus the NeuroKO FACS phenotype panel for the astrocyte hits.
(4) Any compound claim would need a compound perturbation dataset —
none exists locally; genetic candidates only at this stage.

**P2-10 Loop status.** Prediction: mean-shift baseline is the working
engine (0.61/0.42); the oracle experiment shows the two-stage shape
reaches 0.70 in-distribution. Understanding: AD-state signatures are
built and bootstrap-stable; loss of INPP5D/MS4A6A/RABEP1 recreates an
AD-like microglia state in vitro (a usable disease-model assay);
reversal does not transfer across cell types. Candidates (in-silico
hypotheses, NOT treatments): astrocyte COG3, C1orf159, EED, NEK1,
DRG2 knockdowns predicted to partially reverse the astrocyte AD
signature; microglia AGFG2 knockdown predicted to partially reverse
the microglia AD signature (single-signature support — flagged).
Effect sizes are partial (excess cosine ≈ +0.09…+0.15): these are
signature nudges, not cures, and the next step is experimental
validation design above, not bigger claims.
