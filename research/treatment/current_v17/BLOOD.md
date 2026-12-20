# Can a blood test predict whose memory will worsen?

**The models recognized differences between people with and without Alzheimer’s. They didn’t reliably predict who would progress.** Neither score makes a case for choosing lamivudine or saracatinib. A disease label alone doesn’t tell us whose memory and independence a drug could preserve.

![Age and sex got 74% of pairs right. Adding a blood model gave 73% or 71%.](../../../docs/blood-test.svg)

## The question changed when we followed people over time

We trained two ParticleGAN models on blood samples in AddNeuroMed. The [first batch](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE63060) had 145 Alzheimer’s samples and 104 controls. The [second](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE63061) had 139 and 134. We kept mild impairment out of both fits. We can’t tell if the batches share participants.

We then used [a separate study](https://pmc.ncbi.nlm.nih.gov/articles/PMC11697870/). Among 52 people with mild cognitive impairment, 22 progressed to Alzheimer’s within three years and 30 were classified as stable or reverted. We grouped the 67 eligible blood samples by person and used the earliest recorded age, averaging ties. We scored each person once.

The table shows how often the model put the person in the first group higher than the person in the second. Half is chance. Each column uses its own training batch. The first two rows test the other batch. The last row uses the same 52 people for both models.

| Which two groups? | Model A | Model B |
|---|---:|---:|
| Alzheimer’s vs controls | 65% | 70% |
| Alzheimer’s vs mild impairment | 51% | 41% |
| Progressed vs stable or reverted | **48%** (32–65%) | **54%** (38–70%) |

A simple average of the measured differences got 51% and 54% on progression. Matching the training groups by sex and age within two years left 98 and 112 pairs. Performance stayed uncertain at 46% and 56%. These are checks on the same outcome.

[All results](blood/outside.csv) · [Diagnosis and mild impairment](blood/stages.csv) · [Training changes](BLOOD_SUBSETS.md)

## Does RNA help beyond age and sex?

In the [follow-up](BLOOD_FOLLOWUP.md), 51 people had age data. We hid one person from each outcome group at a time and estimated the model on everyone else. We tested all 638 pairs. Those pairs share the same 51 participants. Age alone got 75% right. Age and sex together got 74%. Adding the blood scores gave 73% and 71%. Neither improved both measures of probability error. On 14 pairs matched by sex and age, the original scores got seven and eight right.

Within the original training batches the diagnosis comparison went from 72% to 72% for A and from 62% to 65% for B when going from half to full training. That is weak evidence that adding more samples with a diagnosis alone would solve this.

**What would move a drug forward?** Test at verified active brain exposure and measure whether neurons preserve function. The human question is whether a drug slows loss of memory and daily skills with tolerable harms. A change in a blood-cell score can’t establish that.

[Progression models](blood/progression.csv) · [How people were counted](BLOOD_PLAN.md) · [Samples by group](blood/composition.csv)

## Did ParticleGAN learn the difference?

Yes, within the limits of the input we gave it. On 10,830 shared genes, we ranked RNA abundance within each sample. We fitted the 256 most variable genes, eight components and a mapping back to all genes on training samples alone. At full training size, average agreement with the direction in those eight components was **94% for A and 98% for B** by cosine similarity. Perfect alignment would be 100%. This measures agreement with training data. The [outside comparison](blood/transfer.csv) is what tests usefulness.

We used [ParticleGAN 0.19.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.19.0) with Unified v21 and [both labels in each update](LABELS.md). We kept three folds, two training sizes, two seeds, all 24 main fits and the 750, 1,500 and 3,000 update readings. Including sensitivity checks, we ran 36 fits. They add no people. We compare with the observed difference, the same eight components without the generator and the difference using every training sample. None of the paired 95% ranges on the main outside test ruled out a tie with any of the three.

The intervals use 5,000 resamples of the evaluation participants or arrays, preserving the outcome groups. The same draws compare the methods. They hold the trained models fixed and do not account for earlier searches. We use the archive’s preprocessing and cannot rule out effects shared across samples. The [follow-up questions](BLOOD_FOLLOWUP.md) came after we saw the main result. A separate [drug test](BLOOD_RULES.md) uses CellGemma. No drug responses entered these disease scores.

[Original plan](https://github.com/difflabai/alz-perturb-gan/commit/da6b2b53e4d0c840757b3cf52d14330294c2e048) · [Saved models and directions](https://github.com/difflabai/alz-perturb-gan/commit/d195e6e96701a4ae65445d81636f563e7dc078e5) · [Checks fixed before evaluation](https://github.com/difflabai/alz-perturb-gan/commit/1e46029fd8da38f027db94578fc07e2f321fcace) · [First results](https://github.com/difflabai/alz-perturb-gan/commit/ccef07a69485d438733d9d777ff46e2e852adaab) · [Learning curve](blood/validation.csv) · [Training agreement](blood/tracking.csv) · [Paired differences](blood/paired.csv)

<details>
<summary>Reproduce the comparison</summary>

From this directory use Python 3.11 with the [pinned packages](../requirements.txt). The first two commands check the published files without downloading any individual samples.

```sh
export PYTHONPATH=..:../trial_effects
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B -m unittest test_blood
python -B blood_chart.py --check
```

Keep the archives and participant data outside the repository. Use a new private `CACHE` folder. Put [OP3](../donor_check/REPLAY.md) `GSE279945_sc_counts_processed.h5ad` in `OP3`. Only untreated control wells supply cell profiles here. Set `GEMMA` to the [frozen snapshot](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) for its gene list. In `RAW`, use the [HGNC table](https://storage.googleapis.com/public-download-files/hgnc/tsv/tsv/hgnc_complete_set.txt) from 12 December 2026, [GEO series matrices](https://ftp.ncbi.nlm.nih.gov/geo/series/) and [platform annotations](https://ftp.ncbi.nlm.nih.gov/geo/platforms/) for GSE63060, GSE63061 and GSE282742, with GPL6947 and GPL10558. Use the compressed matrix and annotation files unchanged. Check [file names and SHA-256](blood/data.json). Also download both supplementary expression files from [GSE282742](https://ftp.ncbi.nlm.nih.gov/geo/series/GSE282nnn/GSE282742/suppl/), expected counts and TPM.

```sh
umask 077
python -B blood_vehicle.py "$OP3" "$CACHE"
python -B blood_data.py "$RAW" "$CACHE" "$GEMMA" --check
python -B blood_fit.py "$CACHE" --lock --check
python -B blood_axes.py "$CACHE" --check
python -B blood_subsets.py "$RAW" "$CACHE" --lock --check
python -B blood_validate.py "$RAW" "$CACHE" --check
python -B blood_progression.py "$RAW" "$CACHE" --check
```

These commands use the released model states. To retrain, also run the two commands with `--lock --check` a second time, removing just `--lock`. The CPU fits use deterministic settings. Reproducing every bit also depends on the numerical libraries and hardware.

</details>
