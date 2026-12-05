# APOE ε4 and the risk of brain edema during antibody treatment

For counseling about early symptomatic Alzheimer’s disease, knowing the number of APOE ε4 alleles helps put MRI-detected swelling or fluid accumulation (ARIA-E) in context. In the 76-week TRAILBLAZER-ALZ 2 trial, excess risk on donanemab versus placebo rose from **14.9 percentage points without ε4 to 37.1 points with two copies**. Many events were asymptomatic. Cognition, daily function and serious or symptomatic adverse events remain separate outcomes. [TRAILBLAZER-ALZ 2, Tables 2 and 3](https://doi.org/10.1001/jama.2023.13239)

| APOE ε4 copies | Earlier lecanemab excess risk at 18 months | Later donanemab arm | Later placebo arm | Later excess risk (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| 0 | 5.0 points | 40/255 | 2/250 | 14.9 (10.4–19.9) points |
| 1 | 9.0 points | 103/452 | 9/474 | 20.9 (16.9–25.1) points |
| 2 | 28.9 points | 58/143 | 5/146 | 37.1 (28.3–45.6) points |

The higher-risk group repeated across drugs. Copying the lecanemab subgroup risks understated the absolute excess on the studied donanemab schedule in every group. These are crude within-trial risk differences with Newcombe intervals. Separate trials differed in drug, dosing and eligibility. They provide no randomized comparison between the antibodies. We used the genotype-specific counts in the trial publication. The sponsor’s MRI analysis through 57 days after the last dose lists 102 treated heterozygotes with ARIA-E. Substituting 102 for 103 changes that risk difference by 0.22 points. [Corrected CLARITY safety table](https://pmc.ncbi.nlm.nih.gov/articles/PMC11234521/) · [TRAILBLAZER-ALZ 2](https://doi.org/10.1001/jama.2023.13239) · [Sponsor MRI analysis, Table 1](https://www.lilly.com/hcp/medical-information/answers/what-was-the-incidence-of-aria-in-kisunla-donanemab-azbt-treated-participants-by-apoe-genotype-210721)

**A decision tested directly.** A separate randomized comparison, TRAILBLAZER-ALZ 6, found ARIA-E by 24 weeks in 29/212 (13.7%) on modified donanemab titration and 49/207 (23.7%) on the original schedule. The unadjusted difference was −10.0 points (95% CI −17.4 to −2.5). The US label adopted the modified titration. The dosing trial also measured amyloid reduction. It did not establish equivalent preservation of memory or daily function between schedules. [Titration trial](https://pubmed.ncbi.nlm.nih.gov/40172303/) · [Registered results](https://clinicaltrials.gov/study/NCT05738486?tab=results) · [US prescribing information](https://www.accessdata.fda.gov/drugsatfda_docs/label/2025/761248s004lbl.pdf)

## Transfer to the later trial

The primary model assigned zero excess risk to the two lower-copy groups. Reusing each genotype’s observed lecanemab rates recovered their ordering, with 10.01 points of absolute contrast error averaged over the three groups. The primary model’s error was 19.53 points. These results support using drug- and schedule-specific data when discussing absolute risk. [Individual arm forecasts and observed effects](predictions.csv)

| Forecast | Treatment difference error | Individual arm-risk error |
| --- | ---: | ---: |
| Source arm rates, pooled over subgroups | 13.39 | 7.36 |
| Source arm rates within subgroup | 10.01 | 5.16 |
| ParticleGAN primary | 19.53 | 11.80 |
| ParticleGAN challenger | 19.54 | 11.81 |
| Zero treatment effect (diagnostic) | 24.30 | 12.15 |

Errors are absolute and expressed in percentage points. Each arm contributes equally to the arm-risk error. Each baseline subgroup contributes equally to the treatment-difference error. The zero-effect diagnostic was added after inspecting the forecasts. This retrospective comparison contains one development trial and one evaluation trial. Model draws and seeds add no patients. [Study design and amendments](PROTOCOL.md) · [Development counts](development.csv) · [External observations](evaluation.csv) · [Calculated errors](errors.csv)

## Reproduction

The four saved models use ParticleGAN 0.16.2, the shared ALZ Unified v17 formulation, two fixed seeds per variant and 3,000 updates per fit. From the repository root, install the research dependencies and replay the comparisons.

```sh
python -m pip install -r research/participant_outcomes/requirements.txt
python -B research/replay_treatment.py
```

For this study alone, run `python -B research/subgroup_transfer/score.py`. To refit a checkpoint, run `python -B research/subgroup_transfer/model.py fit primary 22`, using `primary` or `challenger` and seed `22` or `251`. Each saved model records the training counts’ checksum, the formulation checksum and the training error after 300, 1,000 and 3,000 updates. [Formulation](../patient_outcomes/formulation.json) · [Saved checkpoints](fits) · [Scoring implementation](score.py)
