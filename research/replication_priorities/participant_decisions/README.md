# Did gains in word recall coincide with better daily function?

After ten weeks of practice linking everyday tasks to existing knowledge, **18 of 20** participants with mild cognitive impairment recalled more words. **Nine of those 18** also improved on the caregiver-rated Disability Assessment for Dementia (DAD). In the cognitive-stimulation group, 5 of 19 improved in recall and one of those five improved on DAD. Any positive change counted. The size or durability of a personally meaningful improvement was not established. [Mraz et al., trial, table 2 and S1 data](https://doi.org/10.1371/journal.pone.0283449) · [Paired results](paired.csv)

| Ten-week change | Memory strategy (20) | Cognitive stimulation (19) |
|---|---:|---:|
| Both recall and daily function improved | 9 | 1 |
| Only recall improved | 9 | 4 |
| Only daily function improved | 2 | 5 |
| Neither improved | 0 | 9 |
| Mean change in recalled words | +2.55 | +0.21 |
| Mean change in DAD percentage points | +6.86 | +4.25 |
| Mean change in Lawton instrumental activities score | −0.05 | +0.63 |

Two Hong Kong community centres provided each program. Assignment was nonrandom and preceded recruitment. Centre identifiers are absent from the released rows. The authors found a between-group difference in recall, with uncertainty about differences on both daily-function scales (DAD P = 0.36, Lawton P = 0.14). The four paired categories are a retrospective description of completers, and the Wilson intervals describe binomial sampling only. The study identified mild cognitive impairment clinically and did not establish Alzheimer pathology or a reduction in conversion to dementia. [Study design and analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC10042350/)

A model trained only on the 19 cognitive-stimulation participants forecast that **7.0%** of the memory-strategy participants would improve on both measures. The observed rate was **45.0%**. Development frequencies matched on baseline DAD forecast 6.0%. There was just one joint improvement in the training group. Neither method supplied a reliable absolute probability for the other program. [Forecast errors](scores.csv) · [Recorded and predicted risks by baseline function](predictions.csv)

For people already living with early dementia, GREAT provides more direct evidence on the treatment decision. Its randomized trial of 475 people found that individual cognitive rehabilitation improved attainment of the specific everyday goals practiced, with participant and informant ratings agreeing at three months and the advantage maintained at nine months. Table 2 reports an adjusted advantage of 1.58 points on the 0–10 participant goal scale at three months (95% CI 1.27 to 1.90) and 1.71 points at nine months (1.35 to 2.08). The abstract and table give different standardized estimates, so the comparison here uses the table’s original scale. General secondary outcomes did not show a clear benefit. [GREAT trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC6593854/)

## Did participants and caregivers agree on gains in daily function?

Only **2 of the 20** memory-strategy participants had higher scores on all three measures at ten weeks. Among the nine whose recall and caregiver-rated function both improved, two reported better instrumental daily function on the Lawton scale, five reported no change, and two reported worse function. In cognitive stimulation, one of 19 had higher scores on all three. The scales cover different activities and use different raters. These counts use any positive change and retrospectively describe completers at four nonrandomly allocated centres. The previously fitted ParticleGAN estimated improvement on the first two measures. Applying its probability to a three-measure response would change its target. [Participant counts by direction of change](function_agreement.csv) · [Mraz et al., methods, table 2 and participant supplement](https://doi.org/10.1371/journal.pone.0283449)

REDALI-DEM tested a decision that families and therapists can act on. At six German centres, 161 people living at home with mild-to-moderate Alzheimer’s or mixed dementia were assigned to practise two personally relevant tasks either by preventing mistakes or by learning through trial and error. Blinded raters scored videotaped performance. Both groups improved on the practised tasks. At week 16, the reported between-group differences on the 1–7 performance scale were 0.3 points for the first task (95% CI −0.3 to 0.9) and −0.1 for the second (−0.5 to 0.7), based on 140 participants. The study found no clear difference in general assistance needed. It compared two active approaches and cannot estimate what practice added over usual care. Four serious adverse events were reported in one arm and five in the other. Investigators judged all unrelated to study procedures. [REDALI-DEM, methods and table 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC5364615/)

Taken with GREAT, the best-supported treatment target is a specific daily task the person wants to perform, such as making a telephone call. The evidence supports measuring that task directly after practice and at follow-up. General independence, assistance needed and transfer to untrained tasks need their own outcomes. The trials do not establish a superior teaching method or an ML rule for selecting patients.

## Reproduction

The cohort script retrieves the published supplement, verifies its SHA-256 digest and rebuilds aggregate cells. Pass `--source PATH` to verify a local copy. The scoring script reproduces the metrics from the saved development fits. Use the [pinned environment](../risk_readout/requirements.txt) for training. Both ALZ Unified v17 settings, seeds 22 and 251, 3,000 updates, and all four readouts are retained. Each development event is sampled eightfold, with generated odds corrected before combining seeds. [Design](PROTOCOL.md) · [Formulation](../inputs/formulation.json) · [Development counts](development.csv)

From the repository root, run the first checks for the cohort and results. The loop refits all four members and checks ParticleGAN against the latest PyPI wheel.

```sh
root=research/replication_priorities
python3 -B "$root/participant_decisions/cohort.py"
python3 -B "$root/participant_decisions/evaluate.py"
python3 -B "$root/participant_decisions/function_agreement.py"
for setting in primary challenger; do
  for seed in 22 251; do
    python3 -B "$root/participant_decisions/train_profiles.py" "$setting" "$seed" --check-pypi || exit 1
  done
done
```
