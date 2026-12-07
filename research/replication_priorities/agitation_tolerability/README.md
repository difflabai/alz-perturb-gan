# How often do people stop brexpiprazole for adverse effects during treatment for agitation?

Two randomized trials found a short-term reduction in agitation associated with Alzheimer’s dementia. Their rates of stopping treatment for adverse events differed sharply. In multinational trial 213, 12/226 participants on brexpiprazole and 5/116 on placebo stopped for this reason. In the Japanese trial the counts were 38/149 on 2 mg and 25/149 on placebo. An earlier trial’s low discontinuation rate would substantially understate the support a service might need for a population like the Japanese study’s. [Trial 213, tables 2–3](https://doi.org/10.1001/jamaneurol.2023.3810) · [Japanese trial, table 2](https://doi.org/10.1002/alz.14282)

## Agitation, daily function and tolerability

Trial 213 compared scheduled 2 or 3 mg daily with placebo over 12 weeks. The adjusted between-group difference on the Cohen-Mansfield Agitation Inventory (CMAI) was −5.32 points (95% CI −8.77 to −1.87, lower is better). At least 30% symptom improvement was recorded for 96/225 versus 30/116 in its efficacy analysis. The trial did not measure patient function. In Japan, at 10 weeks, the adjusted CMAI difference was −7.2 points (−10.0 to −4.3) for 2 mg versus placebo. Reported mean change on the daily living scale was −0.8 and +0.7 points, respectively. Symptom relief was the demonstrated benefit. [Trial 213](https://doi.org/10.1001/jamaneurol.2023.3810) · [Japanese trial](https://doi.org/10.1002/alz.14282)

In Japan, 24/149 versus 3/149 experienced somnolence and 20/149 versus 0/149 experienced bradykinesia with 2 mg versus placebo. The excess risk of stopping for an adverse event was 8.7 percentage points (unadjusted 95% CI −0.6 to +17.9). In an exploratory direct comparison with the randomized 1 mg arm, 38/149 versus 14/112 stopped, a 13.0-point difference (+3.3 to +22.0). The 1 mg comparison with placebo showed a smaller mean agitation effect. The approved US regimen has a 2 mg target, and the label carries a boxed warning about increased mortality in elderly patients with dementia-related psychosis. These short trials cannot establish longer-term mortality or preservation of daily independence. [Absolute risks and intervals](clinical_contrasts.csv) · [Japanese trial](https://doi.org/10.1002/alz.14282) · [US prescribing information](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=bfc0607a-44d6-410d-bb81-cd5f0f7098e3)

Matching on dose alone does not reconcile the trial counts. Only 1/73 in trial 213’s 2 mg subgroup stopped for an adverse event. In another multinational trial, 283, the registry lists an adverse event as the reason for study discontinuation for 6/140 assigned 2 mg and 8/136 assigned placebo. The Japanese trial enrolled older, lighter patients on average and included many hospital patients. Placebo discontinuations also rose. The data cannot isolate the contribution of age, weight, care setting or reporting practices. [Trial 283 participant flow](https://clinicaltrials.gov/study/NCT01862640?tab=results) · [Japanese trial](https://doi.org/10.1002/alz.14282)

## Can the earlier trial predict events in the new setting?

We fitted the source trial arms separately and evaluated every frozen forecast against Japanese trial. The observed active-minus-comparator difference was **+8.72 percentage points**. Lower Brier scores indicate more accurate event probabilities, weighting the two arms equally.

| Source-only forecast | Active risk | Comparator risk | Predicted difference (points) | Evaluation Brier score |
| --- | ---: | ---: | ---: | ---: |
| Trial arm frequencies | 5.31% | 4.31% | +1.00 | 0.19297 |
| Pooled trial risk | 4.97% | 4.97% | +0.00 | 0.19286 |
| Primary ParticleGAN, positive draws | 5.34% | 3.95% | +1.39 | 0.19336 |
| Primary ParticleGAN, continuous | 5.44% | 3.96% | +1.49 | 0.19315 |
| Challenger ParticleGAN, positive draws | 4.97% | 3.79% | +1.18 | 0.19432 |

The prespecified enriched primary model’s Brier score minus the trial-frequency score was +0.00038 (conditional 95% interval +0.00013 to +0.00070). The source frequencies gave more accurate probabilities in this evaluation. The primary model predicted roughly eight treatment stops in the Japanese active arm, compared with 38 observed. This interval concerns forecast accuracy in the evaluation trial with both trained forecasts held fixed. Ordinary sampling, enrichment, alternate readouts and pooled baselines are retained. [All arm forecasts](forecasts.csv) · [Target effects](effects.csv) · [Score comparisons and intervals](scores.csv)

Using only multinational trial 213, the Jeffreys beta-binomial prediction for people stopping for adverse events was **2–17 in the active arm and 1–18 in the comparator arm**. We observed **38 and 25**. Under the assumed common risk in each corresponding arm, the intervals have at least 95% simultaneous posterior predictive coverage. They allow for source estimation error and target sampling variation. A uniform prior gives the same inside/outside conclusions. [Predictive counts under both priors](predictive_counts.csv)

If the comparator risk in the evaluation setting were already known, carrying forward the source risk difference, risk ratio or odds ratio would give active-arm risks of 17.78%, 20.67% or 20.06%, respectively. The observed active-arm risk was 25.50%. This diagnostic uses target comparator outcomes. None of these aggregate methods can identify individual treatment responders. [Comparator diagnostic](comparator_diagnostic.csv)

## Reproduction

This retrospective check used aggregate counts from publicly reported trials. Each model trained on the earlier trial alone. Both ALZ Unified v17 variants use 3,000 updates and seeds 22 and 251. The trainer checks the ALZ specification digest, the installed ParticleGAN release and the downloaded PyPI wheel and code with `--check-pypi`. The forecast and count checks run from the repository root with the saved fits. The loop reproduces the model fits in the pinned CPU environment. [Design](PROTOCOL.md) · [Formulation](../inputs/formulation.json) · [Training environment](../risk_readout/requirements.txt) · [Context counts](clinical_counts.csv)

```sh
root=research/replication_priorities
study="$root/agitation_tolerability"
python3 -B "$root/clinical_events/evaluate.py" --data-dir "$study"
python3 -B "$study/transfer.py"
for sampling in ordinary enriched; do
  for setting in primary challenger; do
    for seed in 22 251; do
      python3 -B "$root/clinical_events/train_arms.py" "$sampling" "$setting" "$seed" \
        --data-dir "$study" --check-pypi || exit 1
    done
  done
done
```
