# Does increasing donepezil from 5 to 10 mg improve global function?

In a US randomized trial of mild to moderately severe Alzheimer disease, clinicians rated 38% on 10 mg, 32% on 5 mg and 18% on placebo as improved at 12 weeks, using the CIBIC-plus interview with caregiver input. The extra benefit of 10 versus 5 mg was about **6 more people per 100**, with a 95% interval spanning 5 fewer to 17 more. Adverse events led 16/158 assigned 10 mg and 7/157 assigned 5 mg to stop treatment. The 10 mg group spent one week on 5 mg before the increase. Tolerability with a slower increase is a separate question. [Rogers trial, Table 3 and global outcomes](https://doi.org/10.1001/archinte.158.9.1021) · [FDA review, study 301 disposition](https://www.accessdata.fda.gov/drugsatfda_docs/nda/97/020690Orig1s000rev.pdf#page=39)

| Randomized comparison | Additional global improvements per 100 (95% CI) | Additional adverse-event discontinuations per 100 (95% CI) | Model forecast of additional improvements | Direct development-trial forecast |
| --- | ---: | ---: | ---: | ---: |
| 5 mg versus placebo | 14 (4.3 to 23.4) | 2.5 (−1.8 to 7.1) | 16.1 | 37.6 |
| 10 mg versus placebo | 20 (9.4 to 29.7) | 8.2 (2.9 to 14.0) | 15.9 | 31.0 |
| 10 mg versus 5 mg | 6 (−5.2 to 16.6) | 5.7 (−0.2 to 11.8) | −0.2 | −6.7 |

The model learned from a Japanese trial in people with Lewy body dementia. Of those evaluable, 22/31 on 5 mg, 18/28 on 10 mg and 10/30 on placebo improved. Its 10 mg arm spent two weeks on 3 mg and four weeks on 5 mg before reaching 10 mg. The two studies differ in diagnosis, exposure to the full dose, and how clinician and caregiver ratings were obtained. At each dose the primary model overestimated the US probability of improvement. It predicted about 60% on each active dose and 44% on placebo. Its smaller errors for the randomized differences do not support using those probabilities for an individual patient. [Mori trial, dosing and Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC3504981/#tbl3) · [All forecasts and errors](scores.csv)

The trial supports short-term symptomatic improvement at either dose. It leaves the incremental benefit of increasing the dose uncertain. In a separate longer-term trial, AD2000, the three-year estimates for institutionalization were 42% on donepezil and 44% on placebo, and progression of disability was 58% versus 59%. The short-term global rating is insufficient to predict preserved independence. [AD2000 trial](https://pubmed.ncbi.nlm.nih.gov/15220031/)

The US trial published the responder percentages to the nearest whole percent. The endpoint denominators were 152, 153 and 150 for 10 mg, 5 mg and placebo. The analysis carries forward the last on-treatment observation. Scores use the reported percentages. For uncertainty we enumerate every compatible integer numerator and give the outer limits of the unadjusted Newcombe intervals. Discontinuation intervals use the randomized denominators. The treatment and harm percentages are marginal outcomes and cannot be combined into an individual net benefit. [FDA review, CIBIC-plus denominators](https://www.accessdata.fda.gov/drugsatfda_docs/nda/97/020690Orig1s000rev.pdf#page=140) · [Efficacy results](effects.csv) · [Discontinuation counts](withdrawals.csv) · [Discontinuation differences](withdrawal_differences.csv)

## Reproducing the analysis

The four three-arm fits use ParticleGAN 0.16.2 with the ALZ Unified v17 formulation, seeds 22 and 251, and the fixed primary and challenger settings. Only development-trial group counts entered training. Check the published scores offline with the first command. The second reproduces one setting and seed with the pinned training dependencies and verifies the installed package against PyPI. Repeat for both settings and seeds to check every result. [Study design](PROTOCOL.md) · [Training counts](development.csv) · [ALZ configuration](../inputs/formulation.json) · [Dependencies](../risk_readout/requirements.txt)

```sh
python3 research/replication_priorities/external_populations/evaluate.py
python3 research/replication_priorities/external_populations/train_models.py global_improvement primary 22 --check-pypi
```
