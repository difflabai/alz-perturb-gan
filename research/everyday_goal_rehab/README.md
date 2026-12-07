# Can cognitive rehabilitation help someone do an everyday task they choose?

**A home-based program improved how people with mild-to-moderate dementia rated their ability to do the activities they had chosen to work on.** In the 475-person GREAT randomized trial, rehabilitation plus usual care improved the average participant goal-attainment rating over usual care by 1.58 points on a 0–10 scale at three months (95% CI 1.27 to 1.90) and 1.71 points at nine months (1.35 to 2.08). Study partners also rated greater progress. The trial found no clear advantage on the broader secondary measures, including cognition and quality of life. [GREAT randomized trial, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC6593854/) · [NIHR report, Table 11](https://njl-admin.nihr.ac.uk/document/download/2028673)

Goals included using a device, managing a daily routine and remembering names. Therapists assessed what made a task difficult, tried strategies with the person at home and involved a study partner in practice when appropriate. The trial offered ten weekly sessions plus four maintenance sessions. Participants had Alzheimer’s, vascular or mixed dementia, an MMSE score of at least 18 and a study partner. Patients knew whether they received therapy. Independent reviewers judged that none of the 111 serious adverse events reported for patients and study partners were related to participation. UK NICE guidance includes cognitive rehabilitation as an option for supporting functional ability in mild-to-moderate dementia. [Trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC6593854/) · [NICE dementia guidance](https://www.nice.org.uk/guidance/ng97/chapter/Recommendations)

## What happened when services offered a shorter course?

GREAT into Practice typically offered six one-hour sessions. Of **84 people who agreed to receive rehabilitation, 63 started, 54 completed and 49 had a practitioner rating for their first goal**. Practitioners rated 42 first goals at least 75% attained, including 30 fully attained. This gives 86% among rated first goals (Wilson 95% CI 73% to 93%) and a documented high-attainment result for 50% of everyone who had agreed. The latter describes reach and documentation. Missing ratings leave the remaining outcomes unresolved. Illness, family circumstances, service disruption during the pandemic and other reasons affected delivery. The study offered no randomized comparison of six versus ten sessions. [Implementation study, Figure 2 and Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC9925212/)

| First-goal denominator | GREAT trial rehabilitation arm | GREAT into Practice |
| --- | ---: | ---: |
| Rehabilitation arm at baseline or people agreeing to receive it | 238 | 84 |
| Practitioner rating available | 206 | 49 |
| Rated at least 75% attained | 121 | 42 |
| Among those rated | 58.7% | 85.7% |
| Documented among the full group above | 50.8% | 50.0% |

The two programs recruited differently. GREAT asked participants to identify up to three goals at baseline. A later-listed goal could be addressed even if the first-listed one was dropped. Community services usually concentrated on one goal. Changes in selection, which tasks were chosen, how goals were rated and missing outcomes could each contribute to the difference among rated participants. The full-group denominators also refer to different stages of entry. [Trial process evaluation, Table 17](https://njl-admin.nihr.ac.uk/document/download/2028673#page=88) · [Implementation study](https://pmc.ncbi.nlm.nih.gov/articles/PMC9925212/)

**What did people themselves notice?** Among 49 community participants with both self-ratings, the mean first-goal improvement was 4.19 points (SD 2.81, range −1 to +9). A two-point increase on an individual goal is the threshold the trial used for meaningful change. The published summaries imply that **at least 19 and at most 48** of those 49 reached it. These bounds describe what the measured sample permits. The lower bound uses the one-sided variance inequality with outward rounding of the published mean and SD. The negative minimum rules out all 49 improving by two points. The exact count and overlap with the 42 practitioner-rated successes require linked records. [Paired summaries, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC9925212/) · [Bound calculation](evaluate.py)

An earlier Bangor service pilot reported the two-point threshold directly. Eight people chose 16 goals and provided paired self-ratings for 13. Twelve goals improved by at least two points. Two people chose three goals each, four chose two each and two chose one each. The four people with the most goals could account for at most ten successes, so **at least five of the eight people had a documented meaningful gain on an activity they chose**. Two people took part without a carer involved. The report does not link individual gains to carer involvement, and the pilot had no comparison group. [Bangor pilot, NIHR report page 122](https://njl-admin.nihr.ac.uk/document/download/2028673#page=160)

## Can the trial predict attainment under local delivery?

Each model learned the five practitioner rating categories in one study and predicted their distribution in the other, separately for first and second goals. The first goal contributes at most one rating per person. A person with a second goal can appear in both rows, so each order is scored separately. The ranked probability score measures error across all ordered category boundaries, with lower values indicating a better forecast.

| Held-out setting and goal | Observed at least 75% attained | Source frequency forecast | Primary ParticleGAN forecast | Ranked score, frequency / primary |
| --- | ---: | ---: | ---: | ---: |
| Community, first | 42/49 (85.7%) | 58.7% | 55.9% | 0.157 / 0.178 |
| Trial, first | 121/206 (58.7%) | 85.7% | 78.4% | 0.206 / 0.174 |
| Community, second | 7/11 (63.6%) | 53.6% | 55.5% | 0.188 / 0.185 |
| Trial, second | 111/207 (53.6%) | 63.6% | 71.9% | 0.151 / 0.162 |

The primary model missed the community first-goal rate by 29.8 percentage points and the trial rate by 19.6. The challenger also missed the prespecified ten-point tolerance in both directions. Neither forecast qualified for local service planning. Only 11 community second goals received practitioner ratings. The two settings share investigators and intervention methods, and outcome ratings were made by the treating practitioners. A service can track agreement, starts, completions, patient-reported change and practitioner-rated attainment separately to see where access or progress is being lost. [Protocol](PROTOCOL.md) · [All forecasts, scores and observed intervals](results.json)

## What can a person actually do after training?

A smaller randomized delayed-start study used direct observation of a task chosen with each patient and caregiver. Immediately after the first group trained, its performance score rose from 74.8% to 89.9%. Over the same period the waiting group's score moved from 70.0% to 68.0%. These are mean task-performance scores. They do not give the number who could perform the entire task independently. The study enrolled 20 people with Alzheimer’s disease and analyzed 17. The investigators found little evidence that progress spread to general daily function. [Thivierge et al., randomized study](https://pubmed.ncbi.nlm.nih.gov/23871120/) · [Original Table 3](https://www.researchgate.net/publication/250922730_A_Randomized_Cross-over_Controlled_Study_on_Cognitive_Rehabilitation_of_Instrumental_Activities_of_Daily_Living_in_Alzheimer_Disease)

REDALI-DEM compared two ways of practising daily tasks in the home. Blinded raters scored videotaped performance. Both groups improved on the trained tasks, and errorless learning showed no clear advantage over trial-and-error learning. Both groups received structured practice. The controlled evidence supports choosing a meaningful task, observing it before training and reassessing the same task. General independence and durable benefit after support ends remain separate outcomes. [REDALI-DEM trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC5364615/)

## Reproduction

Use Python 3.11, Poppler's pdftotext, and the shared ALZ environment. The source command verifies both public reports by SHA-256. It also accepts local files with `--trial-pdf` and `--practice-xml`. The extraction uses the category counts printed in each table. The eight training runs check the current ParticleGAN wheel and installed package sources and reproduce the saved generator, critic, prior and category draw counts. Each configuration uses the ALZ recipe, 3,000 updates and 4,096 evaluation draws per goal order.

```sh
python -m pip install -r ../replication_priorities/risk_readout/requirements.txt
python -B source.py
for study in great practice; do
  for variant in primary challenger; do
    for seed in 22 251; do
      python -B fit.py "$study" "$variant" "$seed"
    done
  done
done
python -B evaluate.py
```
