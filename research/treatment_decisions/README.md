# Rivastigmine formulation and decisions about Alzheimer’s care

For mild-to-moderate Alzheimer’s disease, IDEAL directly compared a rivastigmine patch with capsules. Over 24 weeks, switching the comparison from capsules to the patch changes the observed counts per 1,000 by **16 fewer clinical responders, 159 fewer people with nausea and 108 fewer with vomiting**. Clinical response required improvement of at least four ADAS-Cog points together with stable or improved daily function and global clinical assessment. These are differences computed from rounded trial percentages in the efficacy and safety populations. The trial gives no direct uncertainty estimate for the patch–capsule responder difference in the cited table. [IDEAL trial](https://pubmed.ncbi.nlm.nih.gov/17646619/) · [EMA responder table](https://www.ema.europa.eu/en/documents/product-information/exelon-epar-product-information_en.pdf#page=44) · [Arm values](arms.csv)

| Outcome at 24 weeks | Patch | Capsules | Placebo |
| --- | ---: | ---: | ---: |
| Clinical response | 17.4% | 19.0% | 10.5% |
| Nausea | 7.2% | 23.1% | 5.0% |
| Vomiting | 6.2% | 17.0% | 3.3% |

The patch and capsule groups each improved by 1.6 ADAS-Cog points relative to placebo. Gastrointestinal tolerability can therefore inform the formulation discussion. The initiation model learned average cognitive effects from oral trials and had no route or safety inputs. The separate six-week galantamine withdrawal experiment favored continuation by 2.3 ADAS-Cog points. In DOMINO-AD, continuing established donepezil also preserved more daily function over 52 weeks in people with moderate-to-severe disease. [Initiation and formulation study](../patient_outcomes/README.md) · [Withdrawal trials and daily function](../treatment_withdrawal/README.md)

Two other comparisons bear on treatment selection. A Gaussian empirical-Bayes forecast had lower error across four antibody confirmation programs than ParticleGAN, 0.216 versus 0.237 CDR-SB points per 78 weeks. In a small exercise trial, a patient’s baseline daily-function score also predicted the 12-week outcome more accurately than ParticleGAN, with RMSE 4.53 versus 6.32 points. These results support using the stronger simple comparator in the next experiment. [Antibody confirmation trials and harms](../trial_replication/README.md) · [Exercise and daily function](../participant_outcomes/README.md)

For the top three marketed predictions, the missing measurement is same-drug neuronal protection at a reachable free brain exposure. The functional model already missed five of 15 held-out doses that met the synapse-rescue threshold. Bromocriptine, a separately tested screen compound, has a small randomized PSEN1 pilot and a registered follow-up. Its patient results apply to that genetic subgroup. The project’s [next experiment](../../RESEARCH.md#next-experiment) gives the controls and functional endpoint for a new candidate. [Marketed candidates and exposure](../candidate_translation/README.md) · [Synapse forecasts and measured rescue](../functional_transfer/README.md)

## Antibody safety and APOE ε4

A model trained on lecanemab underestimated the excess MRI-detected ARIA-E risk on the original donanemab regimen. A randomized trial of modified donanemab titration supplies regimen-specific safety evidence. [Subgroup forecasts and independent trial outcomes](../subgroup_transfer/README.md)

## How the comparisons can be checked

Differences are simple subtractions of the reported arm percentages, scaled to 1,000 people. The source provides rounded percentages for these measures. The responder analysis used last observation carried forward and included 251 patch, 256 capsule and 282 placebo participants. Safety denominators were 291, 294 and 302. Combining marginals from those two analysis populations would not identify responders who also tolerated treatment. One row counts people with the stated outcome during the trial horizon. [Inputs and primary sources](arms.csv) · [Calculated differences](effects.csv) · [Calculation](effects.py)

All six study attempts use ParticleGAN 0.16.2 and the ALZ Unified v17 formulation. From the repository root, the following commands install the pinned research dependencies and replay the models, simple baselines and clinical comparisons.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python -B research/replay_treatment.py
```

The replay uses a temporary copy, regenerates the archived result tables and checks them byte for byte. On first use it downloads the public participant dataset and verifies its SHA-256. Set `PARTICIPANT_SOURCE_CACHE` to reuse a local copy. Checkpoints and model draws are technical replicates. [ALZ formulation](../patient_outcomes/formulation.json) · [Research report and next experiment](../../RESEARCH.md)
