# Which dementia care homes should receive WHELD training first?

**WHELD improved quality of life on average in a randomized trial. We found no reliable way to identify the homes that should go first.** With 33 training places for 67 home ID groups, ParticleGAN estimated **0.7 additional residents per 100** with documented quality of life maintained at nine months compared with allocating places by lottery (approximate 95% interval −3.4 to +4.9). Giving priority to homes with more residents at FAST stage 6, or moderately severe dementia, estimated +2.0 per 100 (−2.1 to +5.9). These are retrospective comparisons of allocation rules at the same capacity. No home received training because of these forecasts. [Frozen primary decision](PROTOCOL.md) · [Model and simple-rule comparisons](block_comparisons.csv)

Two staff champions in each WHELD home trained with a therapist one day per month for four months and received support over nine months. The programme aimed to provide 60 minutes of individually tailored activities per resident per week and to trigger medication reviews. The original trial reported a 2.54-point advantage in proxy-rated quality of life (95% CI 0.81 to 4.28) and 4.27 points less agitation (1.15 to 7.39). Mortality was similar within substantial uncertainty (relative risk 1.08, 0.86 to 1.35). Antipsychotic use did not fall. The direct training cost was £8,627 per home in the study; champion time accounted for 53%. A separate 149-home trial of remotely delivered iWHELD found a 4.99-point benefit (0.28 to 9.70) on a single overall quality-of-life item rescaled to 0–100 at 16 weeks. These trials support investment in staff training. Neither trial evaluated an algorithm for choosing homes. [Original trial, outcomes, harms and costs](https://doi.org/10.1371/journal.pmed.1002500) · [Digital trial, Table 2](https://doi.org/10.1002/alz.13582)

## What happened when places were limited

We trained separate models for WHELD and usual care using 625 residents across 48 home ID groups. Before scoring the remaining 222 residents in 19 groups, we froze predictions for both treatments and nine offers for each allocation rule. Each resident contributed entry quality of life, agitation and dementia stage. Each home was ranked by the mean predicted difference between treatments among its residents. [Resident forecasts](resident_forecasts.csv) · [Frozen home offers](home_offers.csv)

| Training rule | Estimated residents per 100 with documented quality of life maintained, primary block | Difference from lottery across all three blocks, per 100 |
|---|---:|---:|
| Lottery | 37.9 | 0 |
| More residents at FAST stage 6 | 46.3 | +2.0 |
| ParticleGAN | 40.7 | +0.7 |
| Arm-specific logistic regression | 37.2 | +0.9 |
| Nearest measured residents in each arm | 40.8 | +0.1 |
| Greater mean agitation | 37.5 | −0.1 |
| Lower mean quality of life | 35.3 | approximately 0 |

The primary comparison required ParticleGAN to add five documented successes per 100 over every simple rule and have a positive lower uncertainty bound. The model missed that threshold. It estimated 5.6 fewer successes per 100 than the stage rule (−18.9 to +5.8) and 2.8 more than a lottery (−4.7 to +9.3). Of the nine homes selected by ParticleGAN, six actually received WHELD and three received usual care. The stage rule selected three assigned WHELD homes and six usual-care homes. An unadjusted inverse-probability estimate even reversed the comparison with the stage rule. Small numbers make these estimates sensitive to treatment imbalance. In usual-care residents, the model predicted maintenance for 57% on average and 32% had it documented. Logistic regression predicted 43%. [Primary paired differences](policy_contrasts.csv) · [Observed home counts](assigned_counts.csv) · [Sensitivity to adjustment](sensitivity.csv) · [Accuracy on the assigned arm](assigned_arm_accuracy.csv)

The initial 8.4-per-100 advantage for the stage rule over a lottery warranted another check. We held each of the two other blocks out of training in turn and kept the same inputs, models, comparators and capacity rule. The stage rule estimated **6.1 fewer** successes per 100 in block 1 and **5.1 more** in block 2. ParticleGAN estimated +1.6 and −2.0, respectively. Across all homes the estimated advantage of ParticleGAN over stage-based allocation was −1.3 per 100 (−7.9 to +5.3). These blocks had supplied the original development data. Outcomes from all three blocks contributed to the publication that suggested the stage rule. An independent rollout would be needed to establish a selection advantage. [Plan for the additional blocks](TRANSFER.md) · [Block comparisons and alternate outcomes](block_comparisons.csv)

![Estimated additional residents with maintained quality of life per 100 at the same training capacity, by block and across blocks, with 95% home-bootstrap intervals](home_allocation.png)

## What residents experienced

In the primary block, 41/92 WHELD residents and 42/130 usual-care residents had a proxy score at least as high as their own baseline at nine months. The paired scores were available for 60 and 77 residents respectively. **Twenty-six** WHELD residents improved on both proxy-rated quality of life and agitation, compared with **16** in usual care. These are observed resident counts from a cluster-randomized trial. Where both residents and proxies supplied paired quality-of-life ratings, they disagreed on whether quality of life was maintained in 11/31 WHELD cases and 11/24 usual-care cases. The experiment measured neither memory preservation nor independent living. Participants had dementia of potentially different causes. [Clinical outcomes](clinical_outcomes.csv) · [Resident and proxy ratings](proxy_and_self.csv) · [Outcomes by entry stage](baseline_stage.csv)

A missing rating cannot document maintenance. Eighteen WHELD and 21 usual-care residents in the primary block were recorded as dying without follow-up; another 13 and 32 had unknown death status. If every other unmeasured outcome could go either way, the resident maintenance rate ranges from 44.6% to 59.8% in WHELD and 32.3% to 56.9% in usual care. The corresponding allocation advantage of the model over the stage rule can range from −9.1 to +15.8 per 100, with model offers and development adjustment held fixed. These ranges quantify missing information. [Missingness bounds](unmeasured_bounds.csv)

## What can be verified from the public file

The file includes 847 baseline residents. The four-digit ID prefixes give 67 groups with one randomized assignment apiece. We used those prefixes as proxies for care homes. The report describes 69 recruited homes; the file has no separately named home or region field. Participant counts by arm and by FAST stage match the journal's Table 1 exactly at baseline and for the 553 people with a recorded follow-up FAST stage. A broader follow-up flag covers 578 people, and 571 have paired proxy ratings. The public-file baseline means for proxy quality of life and agitation differ from Table 1. The public file also lacks age and sex, which the original analysis used. Our estimates use the archived participant scores and a different endpoint from the published continuous-score analysis. [Public dataset](https://doi.org/10.5061/dryad.75373) · [Journal comparison](journal_comparison.csv) · [Follow-up definitions](followup_definitions.csv)

The allocation analysis uses each home's observed outcome and its randomized treatment with a 1:1 marginal probability, centering each treatment arm on the mean home rate from development. Each home receives equal weight. The intervals resample homes within assignment and, in the combined analysis, within block. They condition on fitted offers and approximate the trial's region- and size-balanced dynamic randomization. Resident-weighted and normalized inverse-probability comparisons are archived. Requiring both a recorded follow-up stage and maintained quality of life gave ParticleGAN an estimated +3.3 per 100 versus lottery across blocks (−1.1 to +7.9). When both quality of life and agitation had to improve, its estimate was +0.9 (−2.6 to +4.3). [Method and alternate endpoints](other_blocks.py) · [All estimates](block_comparisons.csv)

## Reproduce

The 24 arm-specific fits use the latest published ParticleGAN 0.16.2 wheel and the identical ALZ Unified v17 formulation. The two variants produced the same final forecasts at matched seeds in these four-dimensional fits. A redraw from the restored generators exchanged one of nine offers in the primary block, none in block 1 and one in block 2. The default commands check deterministic outputs against the archive. Use Python 3.11 and run from the study directory. [ALZ formulation](../replication_priorities/inputs/formulation.json) · [Release](https://pypi.org/project/particlegan/0.16.2/) · [Primary redraw](fresh_offers.csv)

```sh
cd research/wheld_allocation
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cache=/tmp/wheld-allocation
for block in 3 1 2; do
    python -B fit_wheld.py "$cache" --block "$block" --jobs 8
    python -B offer.py "$cache" --block "$block"
    python -B replay_wheld.py "$cache" --block "$block"
done
python -B evaluate_offers.py "$cache"
python -B interpret.py "$cache"
python -B trial_check.py "$cache"
python -B other_blocks.py "$cache"
python -B figure.py
```
