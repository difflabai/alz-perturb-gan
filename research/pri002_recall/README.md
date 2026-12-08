# Can baseline memory identify who retains an extra word after PRI-002?

The phase 1b study’s signal was specific to **learning a list over three attempts**. Four weeks after stopping PRI-002, the nine treated participants had improved by 2.69 more points on that task than the ten placebo participants. On **recalling the words after a delay**, the drug group gained 1.02 fewer words. ParticleGAN’s baseline-guided selection rule failed both prespecified tests. These data give no basis for restricting a confirmatory trial to the people it selected. [Observed changes](contrasts.csv) · [Decision protocol](PROTOCOL.md)

## What did people remember?

| Baseline to day 56 | PRI-002 mean change | Placebo mean change | Active minus placebo, 95% interval |
| --- | ---: | ---: | ---: |
| Word-list learning, 0–30 | +3.89 (9 people) | +1.20 (10) | +2.69 (+0.13 to +5.25) |
| Delayed recall, 0–10 | +0.78 (9) | +1.80 (10) | −1.02 (−1.98 to −0.06) |
| CDR-SB, lower is better | −0.21 (7 paired) | +0.14 (7 paired) | −0.36 (−1.77 to +1.06) |

The drug group began ahead on delayed recall, averaging 4.67 versus 2.40 words. Adjusting for baseline reduced the day-56 difference to −0.51 words (95% interval −1.55 to +0.53). The table uses unadjusted change and Welch intervals. These exploratory analyses of several outcomes in a small safety study cannot determine a drug effect on memory or daily independence. [Baseline-adjusted result](sensitivity.csv) · [Phase 1b report, Table 4](https://doi.org/10.1038/s41467-025-59295-z)

Seven of eight active recipients and four of nine placebo recipients with measurements at day 28 gained at least one delayed word. At day 56, five of nine active and nine of ten placebo recipients gained a word. Four of eight active and four of nine placebo recipients with both visits sustained that gain at both. At a two-word cutoff, none of eight active and two of nine placebo recipients sustained the gain. Everyone supplied a day-56 delayed-recall score. Individual change can reflect practice, measurement variation and differences at entry. [Paired response counts](retention.csv)

## Did the model identify a subgroup?

ParticleGAN’s mean absolute error was **2.05 words**. Training-arm mean change scored **1.08**, predicting no change scored **1.32**, and ridge regression scored **1.61**. ParticleGAN missed the required half-word improvement over the strongest comparator. Its errors at 750 and 1,500 updates were 1.95 and 2.04 words. Matched seeds produced identical archives for the two settings. Fresh draws changed the forecasts by 0.014 words on average and selected the same people. [Prediction errors](errors.csv) · [Fresh forecasts](fresh.csv)

The model selected seven of 19 people using a minimum predicted advantage of one delayed word. Two had actually received PRI-002 and five had received placebo. The estimated gain under this rule compared with everyone receiving placebo was −0.98 words per eligible person (95% bootstrap interval −1.94 to −0.14). Its advantage over giving everyone PRI-002 was +0.04 words (−0.70 to +0.78) and over the ridge rule was −0.79 (−1.79 to +0.03). No held participant’s pair of baseline scores lay inside the training data’s two-dimensional range in both arms. Nine lay outside both. The estimates use randomized assignments and fixed cross-fitted rules. They are imprecise, include extrapolation and omit model-fitting uncertainty. These hypothetical choices were never delivered to patients. [Selection estimates](selection.csv) · [Baseline coverage](support.csv) · [Commit freezing all predictions and weights](https://github.com/difflabai/alz-perturb-gan/commit/51d2e18cc184e13645204fa4dbef6a0d5c6b2b7d)

## What happened in the larger trial?

The sponsor reported enrolling 304 people with biomarker-confirmed early Alzheimer’s. The baseline and safety slides display 303 participants, with 100 placebo, 100 at 300 mg and 103 at 600 mg. The registered primary efficacy outcome was change in CDR-SB at 48 weeks. The trial missed that endpoint. The sponsor pooled doses for additional analyses because plasma concentrations overlapped. Treatment continued for 48 to 96 weeks depending on enrollment date. This differs from the phase 1b follow-up after stopping. [Trial registry](https://clinicaltrials.gov/study/NCT06182085) · [Sponsor presentation, slides 5–15](https://priavoid.com/wp-content/uploads/2026/11/20261117_Priavoid_CTAD-presentation-2026.pdf)

| Outcome in the larger study | Pooled modified intention-to-treat result | Interpretation |
| --- | --- | --- |
| CDR-SB, week 48 | Both curves worsened by roughly 1.3–1.4 points, read from slide 11 | The primary test failed to establish slower clinical decline. |
| ADAS-Cog13, week 72 | 26.7% less decline, p = 0.102. Scores available for 107 active and 52 placebo participants | The corresponding per-protocol estimate was 35.9%, p = 0.022. The later analysis excluded people who had yet to reach week 72 when the trial closed. The per-protocol analysis also selected on adherence to the protocol. |
| Daily activities, week 72 | 27.1% less decline, p = 0.120. Scores available for 109 active and 53 placebo participants | The slide shows about two points’ separation. Benefit for everyday function remains uncertain. At the primary time point of 48 weeks the difference was 7.5%, p = 0.775. |

Serious treatment-emergent adverse events through week 48 occurred in 8.0% on placebo, 9.0% on 300 mg and 8.7% on 600 mg. The sponsor reported one death per group by week 48. The phase 2 data available here are sponsor-reported group summaries. They provide no individual baseline learning and delayed-recall pairs with which to validate the selection rule. [Safety slide 7](https://priavoid.com/wp-content/uploads/2026/11/20261117_Priavoid_CTAD-presentation-2026.pdf) · [Sponsor’s topline report](https://priavoid.com/2026/11/17/priavoid-announces-topline-phase-2-data-for-oral-all-d-peptide-pri-002-in-alzheimers-disease-at-ctad-2026/)

## Reproduce the inference

The phase 1b authors randomized 19 people with MCI or mild dementia due to Alzheimer’s to 300 mg daily or placebo for 28 days. The model used two baseline measurements and trained on day-28 change in delayed recall. Each person received predictions under both assignments from fits that excluded that person entirely. There were five or six observed training patients per arm per fold. Day-28 recall was missing for one person per arm. The two publications’ aggregate findings were public before we froze the analysis. Individual day-56 scores were first used after committing and pushing the forecasts. Word learning agrees across the source workbook’s Table 4 and Figure 2 worksheets. [Phase 1b study](https://doi.org/10.1038/s41467-025-59295-z) · [Author-deposited workbook](https://pmc-oa-opendata.s3.amazonaws.com/PMC12053642.1/41467_2025_59295_MOESM4_ESM.xlsx) · [Protocol](PROTOCOL.md)

We checked the installed ParticleGAN source against the latest PyPI wheel, version 0.16.2. All 24 fits used the shared ALZ Unified v17 settings, seeds 22 and 251 and 3,000 updates. We sampled 4,096 draws per fit at each of three checkpoints. Each seed’s prediction used the 128 nearest generated baseline profiles in its training scale. Simple rules used the same folds and eligible training observations. Predictions were clipped to the attainable range. The diagnostic below examines the convex hull of the two baseline scores in each training arm. It makes extrapolation visible even when each single score is in range. [Frozen settings](../replication_priorities/inputs/formulation.json) · [Fold support](support.csv) · [Forecasts](forecasts.csv) · [Model archives](weights)

From the repository root, install the dependencies in an isolated Python 3.11 environment and run the following commands. The source loader downloads the workbook and checks its SHA-256. Running without a write flag verifies the committed outputs. The refit checks every saved array, including network parameters and checkpoint draws. Replay restores the generators and checks the original forecasts before drawing a fresh sample.

```bash
python -m pip install -r research/pri002_recall/requirements.txt
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
study=research/pri002_recall
cache_dir=/tmp/pri002-source-data
python -B "$study/fit_recall.py" "$cache_dir" --jobs 4
python -B "$study/predict.py" "$cache_dir"
python -B "$study/predict.py" "$cache_dir" --replay
python -B "$study/support.py" "$cache_dir"
python -B "$study/evaluate.py" "$cache_dir"
```
