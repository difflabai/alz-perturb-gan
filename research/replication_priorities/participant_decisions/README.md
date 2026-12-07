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

For people already living with early dementia, GREAT provides more direct evidence on the treatment decision. Its randomized trial of 475 people found that individual cognitive rehabilitation improved attainment of the specific everyday goals practiced, with participant and informant ratings agreeing at three months and the advantage maintained at nine months. The effect on participant-rated goals at three months was 0.97 standard deviations (95% CI 0.75 to 1.19). General secondary outcomes did not show a clear benefit. [GREAT trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC6593854/)

## Reproduction

The cohort script retrieves the published supplement, verifies its SHA-256 digest and rebuilds aggregate cells. Pass `--source PATH` to verify a local copy. The scoring script reproduces the metrics from the saved development fits. Use the [pinned environment](../risk_readout/requirements.txt) for training. Both ALZ Unified v17 settings, seeds 22 and 251, 3,000 updates, and all four readouts are retained. Each development event is sampled eightfold, with generated odds corrected before combining seeds. [Design](PROTOCOL.md) · [Formulation](../inputs/formulation.json) · [Development counts](development.csv)

From the repository root, run the first checks for the cohort and results. The loop refits all four members and checks ParticleGAN against the latest PyPI wheel.

```sh
root=research/replication_priorities
python3 -B "$root/participant_decisions/cohort.py"
python3 -B "$root/participant_decisions/evaluate.py"
for setting in primary challenger; do
  for seed in 22 251; do
    python3 -B "$root/participant_decisions/train_profiles.py" "$setting" "$seed" --check-pypi || exit 1
  done
done
```
