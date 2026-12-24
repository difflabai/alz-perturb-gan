# Which part of ParticleGAN should the encoder change?

**Change the critic's view of each cell and leave generation in count space.** First require a better prediction for real donors on genes that the critic never gets to grade directly. A favorable result would still leave the harder question of predicting what a medicine does.

## One controlled change

The original [Alzheimer study](https://difflab.ai/news/alz-particlegan/) generated count populations. Its [critic](../../../analysis/default_empf_20261117/vendored/critic.py) already saw a compressed representation. The historical comparison therefore replaces a 50-dimensional PCA transform. A separate raw-count arm in the wider study tests the alternative interpretation of the original proposal.

| Step | How it works |
|---|---|
| Fit preprocessing | Select 2,000 genes on training donors, then center and scale log panel counts with training data only. |
| Train a small encoder | Sample donors with equal expected weight. Mask 40% of standardized entries to the training mean. Reconstruct the hidden entries using a 128-unit hidden layer and a 50-number output. A matched copy also learns to predict the clean representation from a moving-average teacher. |
| Freeze | Use the student encoder without the reconstruction decoder or prediction head. Center and whiten using training observations only. Check the representation rank before whitening. |
| Generate | ParticleGAN supplies a latent draw per bag. A stage-conditioned count generator adds per-cell noise and samples Gamma–Poisson counts with library sizes from training donors. Treat the backward pass through random counts as a biased gradient approximation. |
| Discriminate | For each real or synthetic cell use unmasked PCA or frozen learned features. For each bag present the same 50 means, 50 standard deviations and 50 Fourier summaries to the critic. The raw control uses 4,000 count moments and has a wider first layer. |
| Check | Score synthetic counts outside the encoder using held-out donor profiles, composition, dispersion, sparsity and detection. Compare with measured training averages. Keep models from different experiments separate. |

This adapts the pairing in [Weimin Wu's VC-JEPA](https://github.com/WeiminWu2000/VC-JEPA). That project uses a pretrained scGPT backbone and blood data. This is a smaller model trained from scratch on the study data. Its target is the teacher's representation of the full **observed** cell. Missing RNA remains missing. Neither the objective nor whitening guarantees that nearby cells are biologically interchangeable.

**Freeze for the first comparison.** The critic can backpropagate through the encoder to generated counts, but no GAN optimizer can update the encoder. This keeps the measured reference fixed, permits caching real features, and lets us tell if an apparent improvement survives scoring outside the representation. A jointly trained encoder changes both the representation and the training game. It deserves a separate comparison with an external measurement if there is a reason to try it.

## What scales?

We ran a [storage check](scale.py) using historical training data and JEPA seed 0. We wrote 512 cells at a time. The writer checks finite features, row count, split identity and checkpoint digest, and accumulates covariance across blocks. It then reads the cached values from disk and casts them back to float32 before pooling the 150 critic inputs.

| Measured quantity | Result |
|---|---:|
| Training cells × genes | 14,762 × 2,000 |
| Nonzero fraction in the panel | 5.99% |
| Dense float32 panel payload | 118,096,000 bytes |
| 50 features at float16 precision | 1,476,200 bytes |
| Root mean squared difference in cell coordinates | 0.000208 |
| Root mean squared difference across the 150 critic inputs, 256 bags of 128 cells | 0.0000255 |
| Largest absolute difference across those critic inputs | 0.000222 |

[Exact measurements](results/scale.json) come from one encoder. This measures rounding and batch-size effects before training. The paired benchmark uses full precision. We have no measurement of training accuracy at reduced precision.

[Prima Mente](https://www.primamente.com/challenge/) describes a 150-million-cell atlas, a spring 2027 start and laboratory testing for finalists. These are plans as of 24 December 2026. The challenge calls for a single therapeutic hypothesis with molecular and functional predictions. This work is independent.

At **150 million cells**, 50 float16 values per real cell occupy 15 GB per encoder, compared with 1.2 TB for 2,000 dense float32 counts. Both are decimal payload sizes. The original counts are sparse. The factor of 80 applies to these two dense arrays alone. It says little about total cost. Separate seeds, splits, labels, indices and raw data need additional storage.

For a larger study, split by donor and study first. Read sparse blocks from disk, make local batches by sampled donor and use the [block writer](scale.py) once per frozen encoder. Keep library sizes alongside the real-cell lookup. Generate fresh counts through the differentiable encoder on every update. Keep raw held-out observations for the independent checks. The small-study loader and encoder fitter still materialize their input arrays. They require streamed batch sampling, streaming normalization and a sharded training pipeline before a full atlas run. This study did not train on an atlas of that size.

To repeat the storage test after the encoder fit in the [replay instructions](REPLAY.md), run the following command in the analysis environment with the historical ParticleGAN wheel on `PYTHONPATH`.

```bash
"$PY" scale.py --inputs "$WORK/input" --enc "$WORK/enc" \
  --private "$WORK/latent" --out "$WORK/scale.json"
```

## Where does the boundary belong?

Keep the disease-specific experiment in this Alzheimer's repository beside its comparator, split definitions and checks. A portable interface would return one frozen vector per cell and expose the normalization metadata. Consider moving it into [ParticleGAN](https://github.com/HyperGAN/ParticleGAN) after a second disease validates that interface. The training split, clinical endpoint and evidence decision belong in each disease project.

An encoder owner can maintain masked learning, the training-only transforms, frozen gradients, cache, collapse checks and evaluation outside the critic. A GAN owner can maintain the count sampler, stage conditioning, paired fitting and checkpoint restoration. Jointly agree on the experimental gate before either changes an arm. This is a suggested division of work.

## How much evidence transfers from the other JEPA projects?

We checked the tasks in the source repositories. [Genome-JEPA](https://github.com/WeiminWu2000/Genome_JEPA) tests a sequence design setting. [RNA-JEPA](https://github.com/WeiminWu2000/RNA-JEPA) estimates RNA base pairing. [ProtMotion-JEPA](https://github.com/WeiminWu2000/ProtMotion-JEPA) forecasts future protein coordinates. [VC-JEPA](https://github.com/WeiminWu2000/VC-JEPA) tests cell representations on blood data. [Tissue-JEPA](https://github.com/WeiminWu2000/Tissue-JEPA/tree/b268442da6329ea046732f1ae0cbd462bcaf6861) uses histology and neighboring RNA measurements to identify the cortical layer or white matter when the center measurement is hidden. None of those tasks establishes a common score for how a medicine will affect a person.

**The strongest caution came from a negative control.** We recomputed the seven class F1 scores from the Tissue-JEPA confusion matrices and verified that the counts in the four sections sum to the pooled counts. These are 3,110 masked centers from one test donor. Averaging over three seeds, correct target pairing improved macro-F1 by 1.638 percentage points over supervised training. Shuffled targets recovered 1.561 of those points. Correct pairing beat shuffling by 0.078 points on average and lost on one seed. This checks the [published counts](https://github.com/WeiminWu2000/Tissue-JEPA/blob/b268442da6329ea046732f1ae0cbd462bcaf6861/evidence/scores.json) and the [arithmetic](results/tissue.json). Assessing a new tissue or reproducing the original fits would require additional work.

We therefore specified a [within-cell pairing check](PAIRING_PLAN.md) on independent held-out people in each fold, using two disjoint halves of the observed counts. It evaluates a property of the encoder separately from the downstream GAN gate.

## What remains untested?

* A small prediction residual is compatible with a model that has discarded the signal of interest. Test in gene space and against real measurements. A particle index has no demonstrated cell-subtype identity.
* There are no matched intervention labels here. Moving part of an embedding cannot establish what a gene edit or medicine does. A plausible model can assign high scores to an unhelpful or toxic state.
* Neighborhood conditioning requires linked spatial observations and a donor-held evaluation. Independent DNA, RNA, protein, cell and tissue models have different coordinates and error scales. Their errors have no common biological unit.
* A lung study would need airway or alveolar cell context and clinical exacerbation or function outcomes. A bone study would need remodeling context and fracture outcomes. Reusing software leaves each disease's evidence question open.
