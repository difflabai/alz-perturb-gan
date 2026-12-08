# Can a baseline screen identify who gains memory from cocoa flavanols?

**A low urine flavanol measurement identified a small one-year recall benefit worth trying to replicate. The result did not establish a lasting memory benefit or prevention of Alzheimer’s disease.** Among 426 older adults in the low-urine group who also had a diet score, the cocoa-extract group recalled an adjusted 0.635 more words than placebo on a 20-word test at one year (95% CI 0.07 to 1.20). At three years the estimate was 0.14 words (−0.44 to +0.72). Neither the diet questionnaire nor the frozen benefit model established a reliable way to choose recipients. [Trial](https://doi.org/10.1073/pnas.2216932120) · [Patient data](https://doi.org/10.5061/dryad.m905qfv69)

## Test of the treatment decision

COSMOS-Web randomized 3,562 generally healthy older adults to cocoa extract providing 500 mg/day of flavanols, including 80 mg of epicatechin, or matching placebo as part of a factorial trial. Mean age was 71, 67% were women and 93% were White. Computer testing measured immediate recall. The trial’s overall primary result and its urine and diet subgroup findings were public before this experiment. The new question was whether an inexpensive, prospectively frozen treatment-benefit score could do as well as the urine assay when offered the same number of places. [Original study](https://pubmed.ncbi.nlm.nih.gov/37252983/) · [Frozen analysis protocol](PROTOCOL.md)

We separated people by availability of the baseline urine assay. Of 2,201 without an assay, 1,957 had all training predictors and a one-year score (933 assigned cocoa extract and 1,024 placebo). We trained separate arm models using age, baseline diet quality and baseline recall. All 1,361 participants with an assay were held out. Of these, 1,296 also had complete predictors and 1,226 had a one-year recall score. The deposited bottom urine tertile identified 426 of the 1,296. We gave each competing rule exactly 426 places and committed all forecasts and selections before opening any held individual recall outcomes. [Frozen predictions](https://github.com/difflabai/alz-perturb-gan/commit/8a41679c4dca00ca441aca39b5c7aa11f6fe2ca0)

| Rule selecting 426 people | One-year benefit in selected people, words (95% CI) | Three-year benefit, words (95% CI) | Selected people in the low urine group |
| --- | ---: | ---: | ---: |
| Measured low urine flavanol metabolite | +0.635 (+0.07 to +1.20) | +0.14 (−0.44 to +0.72) | 426 |
| Lowest diet-quality scores | +0.10 (−0.43 to +0.63) | −0.06 (−0.65 to +0.52) | 149 |
| Predicted benefit, real-data ridge regression | +0.38 (−0.18 to +0.94) | +0.29 (−0.28 to +0.86) | 138 |
| Predicted benefit, ParticleGAN-augmented regression | +0.38 (−0.21 to +0.96) | +0.08 (−0.49 to +0.66) | 130 |

Benefits compare randomized treatment assignments within each baseline-defined group. The analysis subtracts a common forecast of follow-up recall trained outside the held cohort. Group membership was fixed before scoring. Each person provides an observation under one assignment. Confidence intervals are nominal, conditional on the learned rules, and the comparisons use overlapping groups. [Effects and measured denominators](randomized_effects.csv) · [Selection overlap](selection_overlap.csv)

![Randomized recall differences at one, two and three years](recall.png)

At one year, the treatment effect was 0.80 words greater in the low-urine group than among the remaining participants (95% CI 0.12 to 1.48). At the same capacity, using the assay in place of random selection implied +0.18 words per eligible person (0.03 to 0.33). The direct, paired comparison of urine- versus model-based selection gave +0.08 words per eligible person (−0.12 to +0.29). That uncertainty leaves their relative clinical value unresolved. Augmentation also missed its prespecified prediction criterion. Root mean squared error for the actually assigned arm was 2.846 words versus 2.841 for ridge using real patients alone and 3.283 for the development arm means. Fresh generator draws gave 2.845. [Policy estimates](policy_values.csv) · [Paired comparisons](paired_policies.csv) · [Held prediction errors](prediction_error.csv)

## How robust is the one-year finding?

Within the low-urine group, 196/206 cocoa and 207/220 placebo participants provided a one-year score. At three years, 172/206 and 195/220 provided a score. Setting missing one-year scores to their baseline values gave +0.66 words. Assigning missing treated participants one word below their baseline and missing placebo participants one word above theirs gave +0.55 (0.01 to 1.09). The bounds of that last interval depend on the assumed changes. [Missing-follow-up sensitivity](missing_followup.csv)

In the whole trial, 3,393 people had paired baseline and one-year scores. The cocoa group gained 0.60 words on average and the placebo group gained 0.53, for an unadjusted difference of +0.07 (−0.15 to +0.29). For all 453 participants in the original low-urine tertile, irrespective of diet-score availability, the corresponding complete-pair difference was +0.81 (+0.19 to +1.44). The authors' repeated-measures model gave +0.73 at one year and +0.20 at three years in this subgroup. These two analyses use the same people and cannot serve as independent replications. [Whole-trial and subgroup changes](trial_effects.csv) · [Original Table 4](https://doi.org/10.1073/pnas.2216932120)

## Could a clinic screen for low intake?

The original study's low urine cutoff was at most 1.42 µmol/L of specific-gravity-adjusted gVLM, a metabolite reflecting flavanol intake. This was a study-relative cutoff. Selecting the 426 people with the lowest diet scores found 149 of the 426 who met the assay cutoff. In an exploratory check we trained a classifier specifically to find low urine levels, with separate people held out in each of five folds. Using half the assays, it found 209/426; testing half at random would find 213 on average. Testing the half with the lowest diet scores found 219. These baseline features would miss about half the low results if used to ration assays. [Assay-screening results](assay_triage.csv)

A single spot measurement also had limited persistence. Among placebo participants with low baseline levels and a follow-up urine sample, 42/65 (65%) still met the cutoff at one year. Among initially higher placebo participants, 32/114 (28%) met it at that visit. Only 65 of the 235 initially low placebo participants were retested at year one. Assignment to cocoa extract changed measured exposure: 16/57 initially low participants who were retested on active treatment were still low at one year. Diet change, biological variability, measurement variation and selective retesting can all contribute. The follow-up assays served only to describe exposure; the treatment comparisons kept the original baseline groups. [Repeat assays and intervals](repeat_assay.csv)

## What would change the treatment decision?

A separate 211-person, 12-week randomized study found a list-learning signal, especially in participants with poorer diets. Its primary object-recognition measure did not improve. That trial used different doses and a different duration. A confirmatory study could prospectively randomize within both low and higher baseline urine strata, repeat the baseline assay to quantify variability, and measure both durable memory and everyday function. The web trial gives no estimate of whether an individual will remain independent longer. [Earlier randomized trial](https://doi.org/10.1038/s41598-021-83370-2)

COSMOS-Mind, an ancillary study of the same parent trial, found a 0.03 SD global cognition difference (95% CI −0.02 to +0.08). Its estimate for probable dementia was HR 0.98 (0.34 to 2.80), based on only 14 cases in total. In the parent trial, nausea was slightly more frequent with cocoa extract (HR 1.06, 95% CI 1.02 to 1.11). The tested formulation and dose define the exposure. The evidence supports independent testing of the low-urine subgroup, and is insufficient to recommend cocoa extract for dementia prevention. [Global cognition](https://pubmed.ncbi.nlm.nih.gov/36102337/) · [Clinical impairment and dementia](https://pubmed.ncbi.nlm.nih.gov/37035889/) · [Parent-trial safety](https://pubmed.ncbi.nlm.nih.gov/35294962/)

## Reproduce the result

ParticleGAN 0.16.2 was the current PyPI release. The code verifies the wheel, the installed package source and the ALZ Unified v17 formulation. It uses both settings, seeds 22 and 251 and three checkpoints. The eight saved fits supplied synthetic training data without increasing the trial's participant count. The commands verify each saved array and regenerate the individual forecasts, effect estimates and screening results. [Specification](../replication_priorities/inputs/formulation.json) · [Generated feature spread](spread.csv) · [ParticleGAN release](https://pypi.org/project/particlegan/0.16.2/)

```sh
python -m pip install -r research/flavanol_memory/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B research/flavanol_memory/fit.py /tmp/cosmos-flavanols --jobs 8
python -B research/flavanol_memory/predict.py /tmp/cosmos-flavanols
python -B research/flavanol_memory/evaluate.py /tmp/cosmos-flavanols
python -B research/flavanol_memory/assay.py /tmp/cosmos-flavanols
python -B research/flavanol_memory/plot.py /tmp/cosmos-recall.png
```
