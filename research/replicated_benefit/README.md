# Which antibodies showed repeat evidence of slower cognitive and functional decline?

CLARITY AD and TRAILBLAZER-ALZ 2 each measured slower decline on the CDR Sum of Boxes. The earlier trials of the same drugs left more uncertainty. None of the four antibodies met this analysis’s requirement for two trials to support a benefit on that particular scale after adjustment across drugs.

## What the randomized trials show

CLARITY AD enrolled people with early symptomatic Alzheimer’s disease and confirmed amyloid. At 18 months, lecanemab recipients declined 0.45 fewer CDR-SB points than controls (95% CI 0.23 to 0.67 fewer) and had a 2.0-point advantage on the ADCS-MCI-ADL daily-function scale (1.2 to 2.8). ARIA with edema or effusion occurred in 12.6% versus 1.7%. For donanemab at 76 weeks, the low/medium tau group declined 0.67 fewer CDR-SB points (0.40 to 0.95) and had a 1.83-point advantage on instrumental activities of daily living (0.91 to 2.75). ARIA with edema or effusion occurred in 24.0% versus 1.9% in the full safety population. Both trials measured average slowing during treatment. The benefit–harm balance for a particular patient depends on clinical eligibility and susceptibility to harm. [CLARITY AD](https://doi.org/10.1056/NEJMoa2212948) · [TRAILBLAZER-ALZ 2](https://jamanetwork.com/journals/jama/fullarticle/2807533)

The lecanemab and donanemab anchors favored treatment on CDR-SB but their intervals crossed zero. EMERGE and ENGAGE disagreed even on the sign for high-dose aducanumab. Both GRADUATE trials left uncertainty about gantenerumab. Some sister trials ran concurrently. CDR-SB was a secondary outcome in the original donanemab trial. This review concerns replication of a named endpoint, and the individual randomized results on cognition, function and safety remain pertinent to treatment decisions. [Prior trial contrasts and clinical sources](../trial_replication/README.md) · [Original donanemab study](https://doi.org/10.1056/NEJMoa2100708)

## An independent trial outside the original panel

SCarlet RoAD randomized people with prodromal Alzheimer’s disease and stopped for futility. Table 2 reports the adjusted 104-week CDR-SB contrast for 225 mg subcutaneous gantenerumab every four weeks versus placebo as +0.18 points (95% CI −0.28 to +0.63, positive means worse). APOE ε4 homozygotes could receive only 105 mg or placebo. We used the published between-group estimate. The trial preceded GRADUATE and used a lower dose. It tests transport across regimens in hindsight. The model assigned a 49% probability to clearing zero at the achieved precision. Adding this independent study left the two-trial conclusion unchanged. [SCarlet RoAD, methods and Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC5723032/#Tab2) · [Trial registry](https://clinicaltrials.gov/study/NCT01224106?tab=results)

## Evidence for benefit in at least two trials

The outcome is a reduction in CDR-SB decline, scaled to 78 weeks using a linear time approximation. For each drug we test the hypothesis that at most one distinct trial population benefited beyond the specified margin. One exceptionally positive trial cannot establish replication. The Bonferroni partial conjunction test uses the second-smallest one-sided trial p-value multiplied by the number of trials minus one. Holm adjustment covers the four drugs within the disease. The primary margin is any benefit, with a one-sided family threshold of 0.025. Larger margins are illustrative, with separate adjustment at each margin. This retrospective test uses selected public trials and unadjusted endpoint contrasts. Each trial’s original outcome hierarchy and multiplicity analysis still matter. [Protocol](PROTOCOL.md) · [Partial conjunction method](https://doi.org/10.1111/j.1541-0420.2007.00984.x)

| Drug | Distinct trials | Two-trial p | Adjusted p |
|---|---:|---:|---:|
| Aducanumab | 2 | 0.5787 | 0.5787 |
| Donanemab | 2 | 0.0708 | 0.2485 |
| Gantenerumab | 2 | 0.1505 | 0.3009 |
| Lecanemab | 2 | 0.0621 | 0.2485 |

One-sided p-values approximate the reported contrast likelihood from its effect and lower-side 95% confidence width on the analysis scale. Rounding can move a nominal boundary. [All trial estimates and margins](evidence.csv) · [Adjusted results](replication.csv)

## Could the first trial predict a favorable confirmation?

We replayed the 16 previously fitted ALZ Unified v17 checkpoints for the four drugs using ParticleGAN 0.16.2. In each case the model had seen one initial estimate from each of three other drugs. We reweighted its draws by the first estimate for the target drug, gave each seed equal weight, and integrated over the uncertainty of a separate confirmation estimate. The event is a lower two-sided 95% normal confidence limit exceeding the chosen margin. These probabilities describe a trial result. They cannot estimate a particular patient’s chance of benefiting. Some antibody trials ran concurrently and trial eligibility and titration differed. [Earlier model fits](../trial_replication/README.md) · [Forecast code](forecast.py)

In the first column of probabilities the later trial supplies its achieved standard error. The second column assumes the later trial has the same standard error as the earlier one. This second calculation can run before anyone knows the later trial’s size or outcome. We added it after inspecting the achieved-precision results. [Planning amendment](PLANNING.md) · [Probability curves at three levels of planned precision](planning_curves.csv)

| Confirmation trial | Probability at achieved precision | Probability at first-trial precision | Favorable interval observed |
|---|---:|---:|---|
| EMERGE | 33% | 35% | Yes |
| TRAILBLAZER-ALZ 2 | 49% | 22% | Yes |
| GRADUATE II | 72% | 73% | No |
| CLARITY AD | 63% | 20% | Yes |

Both scores measure probabilistic accuracy and smaller values are better. We averaged over confirmations within a drug before averaging across the four drugs. The Gaussian method learns a mean and variance from the other three initial trials. The empirical method retains the three discrete estimates. Both update with the target drug’s first result. The same-drug method propagates its first estimate and sampling uncertainty. The zero-benefit model has a 2.5% one-sided false-positive probability at the primary margin.

| Forecast | Brier, achieved precision | Brier, first trial’s precision | Log loss, achieved | Log loss, first trial’s precision |
|---|---:|---:|---:|---:|
| ParticleGAN | 0.3411 | 0.5508 | 0.8899 | 1.3691 |
| Three other drug estimates | 0.3411 | 0.5509 | 0.8900 | 1.3691 |
| Gaussian model | 0.2795 | 0.4675 | 0.7587 | 1.1840 |
| Same drug’s first trial | 0.3186 | 0.4595 | 1.0330 | 1.3179 |
| Fixed zero benefit | 0.7131 | 0.7131 | 2.7730 | 2.7730 |

ParticleGAN missed the prespecified comparison across the three data-based alternatives. At achieved precision, adding between-trial variation of one anchor standard error gave a zero-margin Brier score of 0.3232 and log loss 0.8450. Over the design-based scenarios, the largest absolute difference between the primary ParticleGAN and discrete empirical forecast probabilities was 0.07 percentage points. The two ParticleGAN settings gave identical forecasts. Four distinct drug programs offer limited evidence about calibration in other programs. [Every forecast and observed result](validation.csv) · [Sensitivity to one omitted drug](benchmark.csv) · [Both forecast score comparisons](planning_scores.csv)

## Reproduce

Use the [shared research environment](../clinical_response_replication/README.md). From the repository root, run the following commands.

```sh
python research/verify_formulation.py --check-pypi
python research/replicated_benefit/test_replication.py
python research/replicated_benefit/forecast.py
python research/replicated_benefit/score.py
python research/replicated_benefit/planning.py freeze
python research/replicated_benefit/planning.py score
```
