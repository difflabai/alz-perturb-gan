# Do early cognitive-training contrasts predict later diagnosed dementia?

Could offering processing-speed training help older adults preserve independence or delay a dementia diagnosis? ACTIVE assigned community-dwelling older adults to memory, reasoning or speed training, or a no-contact control. By ten years, its algorithm identified dementia in 59/698 speed-trained participants and 75/695 controls (HR 0.71, 95% CI 0.50–0.998). In the same trial, participants assigned to speed training reported less difficulty with instrumental daily activities at ten years (effect size 0.36, 99% CI 0.01–0.72). The performance-based everyday tasks did not show a corresponding treatment effect. [Ten-year classification](https://pmc.ncbi.nlm.nih.gov/articles/PMC5700828/) · [Everyday functioning](https://pmc.ncbi.nlm.nih.gov/articles/PMC4055506/)

Twenty-year Medicare follow-up covered 2,021 of the original 2,802 participants. There were diagnosed dementia claims for 223/512 participants assigned to speed training and 239/491 controls. The full-arm adjusted HR was 0.87 (95% CI 0.72–1.05). Among people who completed at least eight initial sessions, the within-speed-arm booster assignment comparison had HR 0.81 (0.66–1.00), while boosted speed training compared with the full no-contact group had HR 0.75 (0.59–0.95). These comparisons answer different questions. The all-arm estimate is the appropriate one for discussing an initial offer of speed training. A separate published reanalysis questioned whether the advantage was specific to speed training and identified multiplicity as a concern. [Twenty-year claims analysis, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC12884427/) · [Reanalysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC13284741/)

The three predictions use the observed proportion ever diagnosed during follow-up in the linked no-contact arm. Follow-up ends at diagnosis, death, Medicare Advantage enrollment or study end as applicable. The published hazard models address follow-up time. The raw proportions and their errors below do not adjust for censoring and cannot establish dementia prevention. The two reports share participants. An independent trial with blinded functional outcomes and prespecified dementia ascertainment would address the remaining decision.

An independent randomized trial found fewer new self-reported everyday difficulties after boosted speed training. The larger PACT trial of clinically diagnosed impairment has no posted results. [Independent trials and decision analysis](clinical_decisions/README.md)

## Forecasting the later intervention groups

Each forecast receives the later control rate. The early intervention contrast determines how far its forecast moves from that rate. The unmodified binary encoding produced identical positive draw counts in all arms within every fit. Giving the two classes continuous ranges restored some separation. The percentages below show how much of the original observed log odds difference the primary spread model reproduced in seeds 22 and 251, respectively.

Memory 27%, 65%. Reasoning 17%, 54%. Speed 9%, 3%.

| Forecast | Memory (%) | Reasoning (%) | Speed (%) | Mean absolute error (points) |
| --- | ---: | ---: | ---: | ---: |
| Observed later | 44.77 | 44.42 | 43.55 | — |
| Within-class spread, primary | 46.33 | 47.04 | 48.28 | 2.97 |
| Within-class spread, challenger | 46.16 | 47.21 | 48.20 | 2.94 |
| Binary ParticleGAN, primary | 48.68 | 48.68 | 48.68 | 4.43 |
| Binary ParticleGAN, challenger | 48.68 | 48.68 | 48.68 | 4.43 |
| Observed source odds ratio | 43.60 | 44.06 | 41.99 | 1.03 |
| Half of observed log odds ratio | 46.13 | 46.36 | 45.31 | 1.69 |
| Later control rate | 48.68 | 48.68 | 48.68 | 4.43 |

The primary spread model missed the source-fidelity rule and was less accurate at follow-up than the best simple comparator (observed source odds ratio). The forecast concerns the outcome definition and observation period specified in the protocol. Its error is a descriptive comparison on publicly known results. [Protocol](PROTOCOL.md) · [Earlier counts](early.json) · [Later outcome definitions](followup.json) · [Full results](results.json)

## Reproduce

Use Python 3.11 and the shared [ALZ environment](../replication_priorities/risk_readout/requirements.txt). Each training run checks the latest PyPI wheel, installed ParticleGAN sources and the ALZ formulation digest. Both class encodings contain one scalar for each counted observation. The spread representation changes only values within each outcome class. Generated draws add no participants. The following commands reproduce the public source inputs, all eight fits and the reported errors.

```sh
python -m pip install -r ../replication_priorities/risk_readout/requirements.txt requests
python -B verify_sources.py
for encoding in binary spread; do
  for variant in primary challenger; do
    for seed in 22 251; do
      python -B fit_source.py "$encoding" "$variant" "$seed"
    done
  done
done
python -B score_late.py
```
