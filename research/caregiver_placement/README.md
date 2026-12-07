# Does counseling adult children help a parent with dementia stay at home?

**In a Minnesota randomized trial, 20 of 54 parents whose adult children received counseling entered residential care, compared with 35 of 53 in a contact-control group.** Most of that difference came from fewer moves into assisted living or similar residences. Nursing-home entry alone differed by 6 percentage points, with a 95% interval ranging from 22 points fewer to 10 more. The study supports testing this service with families who want help continuing care at home. Whether it gives parents more days alive at home remains open. [Gaugler et al., primary trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3826164/)

## Which outcomes changed?

Participants cared for a community-dwelling parent with Alzheimer’s disease or a related dementia. The program offered individualized counseling, family sessions, support-group referral and access to a counselor as needs arose. Families averaged 5.2 scheduled individual or family sessions, typically about 100 minutes each, plus additional consultations. Nearly half chose individual sessions only. A second report from the same trial found that caregivers became less distressed by disruptive behaviors. Exhaustion and feeling trapped in the caregiving role showed no clear improvement. [Intervention and uptake](https://pmc.ncbi.nlm.nih.gov/articles/PMC3826164/) · [Caregiver outcomes](https://doi.org/10.1093/geront/gnu125)

| Documented outcome during follow-up | Counseling (54) | Control (53) | Counseling minus control, percentage points (95% CI) |
| --- | ---: | ---: | ---: |
| Any residential placement | 20 | 35 | −29.0 (−45.2 to −10.1) |
| Assisted living, family care home or similar | 9 | 21 | −23.0 (−38.4 to −5.9) |
| Nursing-home placement | 11 | 14 | −6.0 (−21.8 to +10.0) |
| Death from any cause | 22 | 16 | +10.6 (−7.4 to +27.6) |

Assisted living and similar residences accounted for 79% of the crude placement difference. Death can occur after a move, so its row overlaps the placement rows. The death difference is uncertain. Follow-up ranged from 28 to 1,384 days before placement, death, loss to follow-up or study end. The published placement analysis counted one stay followed by a return to the community and one impending admission under rules set before unblinding. The published time-to-placement analysis estimated a 228-day delay and censored deaths without placement. A measure of time alive at home would require dates of death, facility entry and return home over a common period. [Primary trial, Table 2 and survival analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC3826164/) · [Counts and calculated intervals](results.json)

## What can the 19 deaths before placement tell us?

The report gives the pooled number of deaths before a move and each arm’s overall deaths. It does not give the split of those 19 deaths between arms. Given the published margins, between three and 19 could have been in the counseling arm. Each additional such death shifts the comparison because one fewer falls in the control arm.

| Deaths before any recorded placement, counseling / control | Neither event recorded, counseling / control | Difference |
| --- | --- | ---: |
| 3 / 16 | 31 of 54 / 2 of 53 | +53.6 points |
| 17 / 2 | 17 of 54 / 16 of 53 | +1.3 points |
| 18 / 1 | 16 of 54 / 17 of 53 | −2.4 points |
| 19 / 0 | 15 of 54 / 18 of 53 | −6.2 points |

The range of −6.2 to +53.6 points comes from the unknown split alone. One control withdrew after baseline with no follow-up assessment. Assigning that individual an additional unrecorded event raises each difference by 1.9 points. Even complete event counts at each family’s last contact would leave the duration of living at home uncertain. [Every feasible allocation](results.json) · [Trial ascertainment and censoring](https://pmc.ncbi.nlm.nih.gov/articles/PMC3826164/)

## Can results from other trials recover the missing split?

Two trials reported deaths before nursing-home placement in both arms. We tested each trial in turn, fitting the model on the other trial and supplying only the reserved trial’s number without recorded placement in each arm and the pooled number who died before placement. The equal-odds baseline apportions deaths in proportion to the number without placement. A second baseline transfers the observed odds ratio between arms from the training trial. The error below concerns the expected number of deaths before placement in the counseling arm. The forecast is about a group count. [Protocol and acceptance rule](PROTOCOL.md) · [Fit records and probability scores](results.json)

| Reserved counseling-arm count | Observed | Equal odds forecast | Training odds forecast | ParticleGAN primary | ParticleGAN challenger |
| --- | ---: | ---: | ---: | ---: | ---: |
| New York spouse trial, 128 deaths before placement across arms | 67 | 67.61 | 66.02 | 67.61 | 67.61 |
| Dutch family-meetings trial, 9 deaths before placement across arms | 4 | 4.35 | 4.24 | 4.35 | 4.35 |

All eight ALZ-formulation fits produced identical positive-draw counts for the two arms within each fit. Both variants thus matched the equal-odds baseline in both trials, including the probability assigned to the true split. The primary method failed the acceptance rule. The Minnesota result is reported as the full range above. The transfer studies also differ in program, length of follow-up, dementia diagnosis and how residential placement was defined.

## What supports a practical treatment decision?

- In the original New York trial of 406 spouses caring for people with Alzheimer’s disease, counseling and ongoing support reduced the adjusted rate of nursing-home placement (hazard ratio 0.72). A competing-risk analysis of the same cohort observed 100 versus 111 admissions and 67 versus 61 deaths without documented admission. The two publications follow the same families. [Original trial](https://pubmed.ncbi.nlm.nih.gov/17101889/) · [Competing-risk analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC2811964/)
- In the Dutch trial all 192 families had placement or censoring information through 18 months. There were 23 versus 18 placements and four versus five deaths before placement. This left 69/96 versus 73/96 alive without prior nursing-home placement, a difference of −4.2 points (95% CI −16.4 to +8.2). Only 53/96 intervention families completed the preparation plus at least three meetings. Additional counseling was common in both arms. The study enrolled several types of dementia, including 110 people with Alzheimer’s disease. [Joling et al., primary trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC3410917/)
- In a separate three-country study of spouses of people with Alzheimer’s disease taking donepezil, the shorter counseling program improved caregiver depressive symptoms. The adjusted nursing-home admission hazard ratio was 1.06 (95% CI 0.63 to 1.78). Family support can have a measurable benefit for the caregiver even where its effect on placement is uncertain. [Caregiver depression trial](https://pubmed.ncbi.nlm.nih.gov/18978250/) · [Patient placement follow-up](https://pubmed.ncbi.nlm.nih.gov/19705519/)
- The NHiCE trial directly compared NYU counseling with REACH-OUT, another caregiver support program, in 221 Hispanic caregivers. About 63% were adult children. At six months average burden scores had fallen by 4.6 points with NYU counseling and 5.2 points with REACH-OUT. The randomized comparison showed no clear advantage for either program on burden or depression. With two active programs, the changes within each arm cannot isolate a benefit over usual support. [NHiCE comparative-effectiveness trial](https://pubmed.ncbi.nlm.nih.gov/30084133/)

The next replication should offer the flexible counseling format to families who want it, record what support usual care already provides, and compare days alive in the family's preferred setting at a fixed follow-up. Record caregiver distress and burden alongside moves, deaths and returns home. A planned move can meet a family's goals. These studies give no basis for using model predictions to decide who should move or for claiming preservation of memory.

## Reproduction

The published counts, including source locations, are in [studies.json](studies.json). From this directory, the first and last commands below can verify all source histograms, feasible allocations, intervals and scores offline when the archived fits are present. Refitting requires the shared ALZ training environment and internet access for the PyPI wheel check.

```sh
python3 -B source.py
python3 -m pip install -r ../replication_priorities/risk_readout/requirements.txt
for source in new_york netherlands; do
  for variant in primary challenger; do
    for seed in 22 251; do
      python3 -B fit.py "$source" "$variant" "$seed" || exit 1
    done
  done
done
python3 -B evaluate.py
```
