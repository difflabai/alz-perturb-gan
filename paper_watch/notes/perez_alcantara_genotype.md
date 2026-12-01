# Perez-Alcantara genotype-conditioned microglia — iteration log

Find: Washer & Perez-Alcantara et al., Nature Genetics 2026
(briefed cycle 3); data access solved cycle 8 (2026-11-20).
Route: NEW DISTRIBUTION — expression conditioned on donor
genotype x stimulation state in pooled iPSC-derived microglia
(261 donor lines; states: Untreated / LPS / IFN).

Data: Zenodo concept doi 10.5281/zenodo.16684931, v3 doi
10.5281/zenodo.21471267 (2026-07-21), CC-BY 4.0, public.
Per-treatment h5ad + metadata zips (Untreated 5,727,317,598 B;
LPS 4,005,023,329 B; IFN 3,549,447,433 B); donor VCF
microglia_samples.GRCh38.filtered.with_X.vcf.gz (6,279,692,482 B);
nominal eQTL zip; CRISPR_raw_data.zip. Code:
github.com/TrynkaLab/Perez_Alcantara_pooled_iMGL.
Unverified until landing: whether the h5ad objects carry raw
counts or normalized values; donor demultiplexing fields in the
metadata CSVs.

Design (planned): state-split fits only (the paper's own lesson:
perturbation/genotype effects are context-signed — TREM2 in
microglia vs macrophages). Start Untreated: loader + sanity
(per-donor cell counts, donor assignment rate), then a small
conditional ParticleGAN fit (unmodified EMPF) conditioned on
donor genotype group at one AD locus vs shuffled-genotype arm +
mean/linear baseline; donor is the unit in every split.

## Iteration log
- Iteration 0 (data) — RUNNING 2026-11-20: Untreated zip
  downloading via resumable curl (log data/perez_download.log).
  LPS/IFN/VCF follow after the counts check on Untreated.
- Iteration 0 COMPLETE 2026-11-22 (evening check, cycle 10):
  untreated_h5ad_and_metadata.zip assembled at exact size
  5,727,317,598 B (all 16 parts verified).
- Iteration 1 (loader + sanity) — 2026-11-22, cycle 11:
  tests/test_perez_genotype.py + loaders in alztest/data.py.
  Metadata sanity PASSED (pytest, 2026-11-22): 862,274 cells;
  242 donors (of 261 lines; 19 absent or below reporting in the
  Untreated arm); per-donor cells min 1 / median 743 / max 67,622;
  195 donors >= 100 cells, 176 >= 200, enough to split every dosage group. Demultiplexing: mean prob_max 0.9993,
  best_singlet agrees with donor_id on every row. Composition
  caveat: merged_clusters are 87% DAM-labelled (751,399), 10.9%
  Proliferating, 2.0% CAM, 39 IRM cells — the "untreated" cultured
  state is already DAM-dominated in this model system, so
  genotype-conditioned contrasts here are contrasts WITHIN a
  DAM-like state, not homeostatic microglia. 16 pools, 14
  sequencing batches. The splits stratify dosage; pool overlap is audited below.
  Counts-vs-normalized check: PENDING — the h5ad inside the zip is
  31,365,866,293 B uncompressed; extraction was at ~26 GB when
  this was written and the test skips cleanly with the byte count
  until it completes. Iteration 2 (genotype-group conditional fit,
  Untreated only) waits on that check plus the VCF download.
- Counts check RESOLVED 2026-11-22 (pytest 2 passed): the
  extracted h5ad (862,274 x 36,497) holds RAW COUNTS
  (frac_integer 1.0 on a 2,000-row probe, max 2493) — iteration 2
  preprocessing log-normalizes from counts, as in the other
  conversions. obs carries donor_id / pool / treatment /
  sequencing_batch. Genotype VCF (6.28 GB) downloading under the
  resumable fetcher; iteration 2's locus grouping waits on it.
- 2026-11-23 (cycle 12): nominal_eQTL.zip LANDED byte-exact
  (835,253,235 B, assembled 2026-11-23 16:50 UTC, size-verified
  against the Zenodo record) — the eQTL layer is in hand for
  locus prioritization in iteration 2. The VCF fetcher was found
  DEAD again (VM-restart pattern; ~54% banked: 7 of 16 parts
  complete, 8 partial, part 15 absent) and was relaunched this
  cycle via scripts/parallel_download.py against the Zenodo API
  content URL (record 21471267, total 6,279,692,482 B verified
  via the API this cycle). Iteration 2 still waits on VCF
  assembly; on landing, the grouping uses the paper's own
  nominal-eQTL hits to pick the locus, not a fishing pass.
- 2026-11-23 (evening): VCF LANDED byte-exact (6,279,692,482 B,
  all 16 parts verified) — iteration 2 unblocked.
- 2026-11-25 (cycle 13): BIN1 dosages extracted from the VCF
  (scripts/perez_extract_bin1.py): variant 2_127135234_C_T,
  the strongest AD-locus eQTL in the untreated nominal table
  (p=7.05e-22, AF=0.392, slope +0.78); 261 samples, dosage
  0/1/2 = 90/134/37. Test written:
  tests/test_perez_genotype_fit.py (donor-split 80/20 stratified
  by dosage, cap 300 cells/donor, >=200 cells/donor, PCA-30,
  unmodified EMPF 300 steps; arms: shuffled-genotype,
  mean-shift, dosage-0-only).

## Iteration 2 — genotype-conditioned fit (BIN1, Untreated)
- Attempt 0 (2026-11-25): FAILED at the test's own gate —
  "only 14 genotyped donors with >=200 cells". Diagnosis
  (data handling only): VCF sample names are full HipSci ids
  (HPSI0114i-bezi_3); metadata/h5ad donor_id is the short
  suffix (bezi_3). Fix in alztest/data.py
  (perez_bin1_genotypes): suffix registered as an alias key
  after verifying 261 samples -> 261 unique suffixes, zero
  collisions, zero dosage conflicts; all 242 metadata donors
  match; 176 donors >= 200 cells (dosage 0/1/2 = 63/90/23).
- Attempts 1-2: prep died silently twice (empty log, process
  gone) — anndata's backed row slice over the 30 GB object,
  the cycle-12 NeuroKO-astro OOM seam (attempt 2 confirmed
  OOM-killed, exit 137, under the tracked driver). Fixed with
  the lean h5py CSR block reader (the NeuroKO pattern) in
  scripts/perez_fit_driver.py v2: same design, prep peak
  ~1.6 GB during loads vs death at ~3.1 GB on the anndata
  path; prep caches to npz per seed. One logged deviation:
  capped-cell draws iterate donors sorted (the test iterates
  a set — hash order, already cross-process nondeterministic;
  the donor split is identical).
- Seed 0 RESULT (train 41,573 / test 10,487 cells): model ED
  0.308 vs shuffled 0.318, mean-shift 0.128, dosage-0-only
  0.122; shift cosine model -0.078 vs shuffled -0.101,
  mean-shift +0.050. NOT PROVEN on seed 0: the generator is
  ~2.5x worse than sampling real dosage-0 cells — the
  marginal-fit failure shape of GSE289721/NeuroKO — and the
  BIN1 cis effect itself is small in 30-PC space (mean-shift
  is slightly worse than dosage-0-only: 0.128 vs 0.122), expected for a
  single-gene cis-eQTL diluted across a 2,000-gene PCA.
  Seeds 1-2 running to complete the gauntlet; verdict and
  the iteration-3 candidate (a cis-target-subspace readout —
  score deviation where the eQTL actually acts, per the
  effect-size-stratification lesson of the Sci Adv benchmark,
  cycle 9) land on completion.
- Seed 1 RESULT (train 41,509 / test 10,551): model ED 0.374
  vs shuffled 0.394, mean-shift 0.176, dosage-0-only 0.127;
  cosine -0.063. Seed 2 RESULT (train 41,411 / test 10,649):
  model ED 0.397 vs shuffled 0.428, mean-shift 0.233,
  dosage-0-only 0.226; cosine +0.051.
- ITERATION 2 VERDICT (3-seed gauntlet): NOT PROVEN. The
  conditional model beats its shuffled-genotype twin on ED
  on every seed (0.308<0.318, 0.374<0.394, 0.397<0.428) —
  the two fitted models differ; the later audit below identifies a cell-shuffle/seed confound — but loses
  decisively to the no-fit arms (dosage-0-only 0.122/0.127/
  0.226; mean-shift 0.128/0.176/0.233) and no arm recovers
  the shift direction (cosines ~0 for model AND mean-shift).
  Two separable findings: (1) marginal-fit failure, third
  dataset class (after GSE289721 + NeuroKO): at the company-
  standard 300-step budget the generator's samples sit
  farther from held-out real cells than real control cells
  do — handed to the working-GANs effort with numbers,
  not fixed here. (2) The data showed little recoverable directional signal
  in this whole-transcriptome 30-PC readout (mean-shift ~
  control-only on seeds 0-1): a single-gene cis effect is
  diluted by construction in this readout.
- Iteration 3 (historical plan, readout only): score the
  same fits on a cis-target subspace (BIN1 + its untreated
  nominal-eQTL target neighborhood) instead of the full
  30-PC space; arms unchanged. If the model cannot beat
  control-only even where the eQTL acts, the genotype
  conversion closes as an honest negative at iteration 3-4.

## Closure and reproducible follow-up

The reported six-gene readout recovered a shift direction at all three seeds.
Energy distance to held-out cells was higher than dosage-0 resampling each
time. Mean shift recovered the direction more closely each time. These
are rounded numbers from the author's iteration-3 comment. The PR did
not include the six gene IDs, trained fits or per-donor scores needed to
reproduce that readout exactly. [Iteration-3 record](https://github.com/difflabai/alz-perturb-gan/pull/42#issuecomment-7293060934)

| Seed | EMPF shift cosine | Mean-shift cosine | EMPF ED | Dosage-0 ED |
|---|---:|---:|---:|---:|
| 0 | 0.478 | 0.963 | 0.085 | 0.060 |
| 1 | 0.642 | 0.926 | 0.118 | 0.074 |
| 2 | 0.423 | 0.875 | 0.140 | 0.038 |

The released untreated nominal eQTL table lists three phenotypes for the
exact biallelic variant `2_127135234_C_T`. BIN1 (ENSG00000136717) has
slope 0.778 and nominal p = 7.05 × 10⁻²². ERCC3 (ENSG00000163161,
p = 0.138) and MAP3K2 (ENSG00000169967, p = 0.552) complete the three.
The file is the untreated, non-proliferating 500 kb window table within
`nominal_eQTL.zip`, member CRC32 `8a14f04d`. These listed phenotypes
define a separate, fixed panel before scoring. The source includes
the donors evaluated here, so locus selection is cohort-informed.
[Public release, version 3](https://zenodo.org/records/21471267)

The full untreated ZIP matched the published MD5
`07168dd9916440f9e827caf74c3ac180`. The release VCF index matched
MD5 `62ba1e76139de33b938588fbcf3ccc25`. Reading its indexed locus
and header yielded 90/134/37 complete 0/1/2
dosages across 261 donors. Untreated metadata contains 862,274 cells
from 242 donors. The eligible 176 have 63/90/23 donors by dosage.
All three splits reproduce the recorded capped train/test cell counts
exactly and hold out 36 donors (13/18/5 by dosage). Respectively 16, 15
and 16 of the 16 culture pools span training and test donors. These
splits assess new donors in largely shared pools. They do not establish
transfer to new culture batches, stimulation states or patient tissue.

### Three-gene development comparison

Fit the three-dimensional log1p(CP10K) distribution directly, retaining
the 200-cell eligibility threshold, 300-cell donor cap, 80/20 stratified
donor split, 300 updates, seeds 0–2 and the original strict gate. Each
split standardizes features on its training cells. The genotype-shuffled
model now assigns one permuted label per training donor and uses the same
initialization seed as the conditional model. The historical 30-PC code
shuffled cell labels and changed the model seed, so its model–shuffled
difference alone does not establish a genotype effect.

Run from the repository root with the paper-watch dependencies. Extract
the untreated zip under `$PEREZ_DATA_DIR/perez_untreated/` and provide
the release VCF. Keep individual-level files in local storage.

```bash
export PEREZ_DATA_DIR=/path/to/perez-data
python paper_watch/scripts/perez_extract_bin1.py \
  "$PEREZ_DATA_DIR/microglia_samples.GRCh38.filtered.with_X.vcf.gz" \
  "$PEREZ_DATA_DIR/perez_bin1_genotypes.csv"
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python paper_watch/scripts/perez_fit_driver.py \
  --space cis --steps 300 --out /tmp/perez-cis.json 0 1 2
```

The output records the V-statistic energy distance averaged equally over
dosages 1 and 2, the corresponding shift cosines and a scientific gate
requiring all three seeds to beat every comparator on ED and exceed 0.3
cosine. Add `--require-proven` to exit nonzero when the gate fails.
`--space genome` runs the 30-PC comparison with the same corrected donor
shuffle. The gate uses pooled, capped-cell scores from overlapping donor splits.

The follow-up also scores sampling real training cells of the matching
dosage as an empirical reference. Each seed reports both dosage groups
separately. The historical gate retains its three original comparators.
A second comparison scores each held-out dosage-1 or dosage-2 donor
against the same-size empirical and model draws (512 cells), then averages
the model-minus-empirical difference equally over dosages and over donors
within dosage. Its paired percentile interval resamples donors 5,000
times within each dosage. It is conditional on one training split and fit;
the five dosage-2 donors limit precision.

### Measured three-gene results

On all three donor splits the three-gene EMPF fit recovered the direction
of the expression shift and had lower pooled ED than its donor-shuffled
and dosage-0 controls. Mean shift and same-dosage empirical sampling
had lower pooled ED on every split. The predeclared scientific gate
therefore failed. [Per-dosage scores and environment versions](perez_bin1_three_gene_results.json)

| Seed | EMPF ED | Shuffled ED | Dosage-0 ED | Mean-shift ED | Same-dosage empirical ED | EMPF shift cosine |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 0.0566 | 0.0749 | 0.1144 | 0.0459 | 0.0210 | 0.960 |
| 1 | 0.1144 | 0.1206 | 0.1282 | 0.0680 | 0.0388 | 0.912 |
| 2 | 0.0592 | 0.0709 | 0.0945 | 0.0539 | 0.0139 | 0.976 |

The same-dosage empirical reference had lower ED than EMPF on **each of
the six individual seed–dosage comparisons**. At the donor level,
EMPF-minus-empirical ED was +0.054 (95% bootstrap interval +0.042 to
+0.066), +0.060 (+0.050 to +0.070) and +0.025 (+0.006 to +0.045).
The pooled advantage over shuffled labels came primarily from dosage 2,
where just five donors were held out in each split. On dosage 1, shuffled
labels gave lower ED than the true labels in two splits. For this panel,
matching the training donors' dosage is the strongest tested distribution
baseline. The smaller panel, separate fits and corrected comparison arms
limit attribution of differences from the historical six-gene analysis.
