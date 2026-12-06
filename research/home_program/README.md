# Can home therapy help someone with dementia do more for themselves?

The largest benefit in a Dutch occupational therapy trial did not carry over to German routine care. For a person with early-stage dementia who wants help with a particular daily task, a separate randomized trial supports practicing personally chosen goals at home. The evidence for reducing overall dependence is weaker.

## How much help did people need?

The Dutch and German trials used the same eleven-item IDDD performance scale. A carer rated how often the person needed help with tasks such as dressing, preparing a meal, using the phone and handling money. Scores range from 0 to 44. The table expresses positive differences as less help needed with ten home visits. [Dutch trial, Table 2](https://www.bmj.com/content/333/7580/1196) · [German trial, Table 3](https://pmc.ncbi.nlm.nih.gov/articles/PMC3191435/)

| Six-week comparison | Difference in assistance, IDDD points (95% CI) |
| --- | ---: |
| Netherlands, ten occupational therapy visits versus waiting list, adjusted | +11.7 (+9.7 to +13.6) |
| Germany, ten visits versus one home consultation, observed group means | −0.8 (−4.6 to +3.1) |

The German participants already needed less help at entry, averaging about 15 IDDD points versus 24 in the Dutch study. Its therapists also delivered the program across multiple centers. The German six-week comparison uses the 54 of 71 and 50 of 70 randomized pairs included in Table 3. Accounting for the 1.3-point baseline imbalance by subtracting the two mean changes gives +0.5 points. If every randomized pair outside the table could score anywhere from 0 to 44, the full-sample six-week contrast could range from −11.8 to +11.3 points. These are bounds based on rounded observed means. This calculation assumes a six-week rating could be defined for each omitted pair and does not include sampling uncertainty. The investigators’ mixed-model sensitivity using all randomized patients also found no clear difference. The trial reported no intervention-associated adverse events. [German methods and sensitivity analysis](https://pmc.ncbi.nlm.nih.gov/articles/PMC3191435/) · [Reproduced calculations](sensitivity.json)

## What improved when patients chose the task?

In the UK VALID trial, 468 dementia–carer pairs were randomized to COTiD-UK or usual care. At 26 weeks, the adjusted difference on the Bristol Activities of Daily Living Scale was +0.35 points (95% CI −0.81 to +1.51, higher means more dependence). The baseline-adjusted primary analysis included 364 pairs. Of 249 assigned the intervention, 227 set goals, and 91% of those goals were partly or fully achieved. The control group did not have corresponding goal ratings. [VALID trial, Table 2 and goal records](https://pmc.ncbi.nlm.nih.gov/articles/PMC7781374/)

GREAT measured goal performance in both randomized groups. Each person chose up to three goals before allocation. Ten home rehabilitation sessions over three months and four maintenance sessions over the next six months improved participant-rated attainment by 1.58 points at three months (95% CI 1.27 to 1.90) and 1.71 at nine months (1.35 to 2.08) on the ten-point scale. Study partners also reported gains. Participants and partners knew their assignments, while researchers conducting follow-up were masked. The trial enrolled people with Alzheimer’s, vascular or mixed dementia, an MMSE of at least 18, and an available study partner. The improvement concerns practiced goals. The trial did not show wider gains in cognition or quality of life. This supports agreeing on a task and measuring it in the home when choosing this service. [GREAT randomized trial, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC6593854/)

## Did individualized rehabilitation help people remain in the community?

A separate French trial, ETNA3, randomized 653 people with Alzheimer’s disease across four groups. Its primary endpoint, two-year survival without moderately severe or severe dementia, showed no clear benefit. Residential placement was secondary. Tables 2 and 3 report 23 recorded placements among 157 assigned individualized rehabilitation and 35 among 154 assigned usual care, or 8.1 fewer per 100 randomized (unadjusted 95% CI 0.6 more to 16.7 fewer). Counting missing outcomes as failures gave 30 versus 42 placements, or 8.2 fewer per 100 (1.2 more to 17.4 fewer). We used the arm headings in the tables to assign the counts. [ETNA3 trial](https://pubmed.ncbi.nlm.nih.gov/26572551/) · [Trial design and primary endpoint](https://pubmed.ncbi.nlm.nih.gov/24011983/) · [Placement calculations](placement_results.csv)

The missing-as-failure table adds seven placements per arm. Assigning just those additional cases in opposite directions gives a sample range from 3.6 to 12.6 fewer placements per 100 on individualized rehabilitation. This comparison depends on those seven cases covering the unknown placement outcomes in each arm. Both same-rule confidence intervals include no difference. The authors’ time-to-placement analysis favored rehabilitation (P = 0.01). Individual time alive at home, competing deaths and reasons for placement cannot be reconstructed from the arm counts. This exploratory follow-up was added after the functional forecast comparison. It supports measuring residential placement directly in the next evaluation.

## How well did the model predict the German result?

ParticleGAN predicted 10.4 fewer assistance points (central 80% prediction interval 7.8 to 12.5). The observed estimate was −0.8. Its absolute error was 11.2 points, compared with 0.8 for a forecast of no added effect. The German contrast was 12.5 points smaller than the Dutch one (approximate independent-trial 95% CI 8.2 to 16.8 smaller). Comparator, population, therapist experience and statistical adjustment all changed. The trials cannot isolate how much each change contributed. [Frozen forecasts](forecasts.csv) · [All seven methods](scores.csv) · [Observed contrasts](results.csv)

## Reproduction and interpretation

The earlier discrepancy model was fit on eight pairs of drug trials from the other two diseases. Its four saved fits use ParticleGAN 0.16.2 and the exact Alzheimer’s Unified v17 configuration, with seeds 22 and 251 for each of the two transport settings and 3,000 updates per fit. The historical model learns how far one trial estimate can move from another in units of their combined standard error. It has no patient, comparator-intensity or therapist-level features. Here the home programs are external tests. The two extra reference forecasts center on no effect and on half of the earlier effect. The primary model missed the prespecified comparison. [Design](PROTOCOL.md) · [ALZ formulation](../patient_outcomes/formulation.json) · [Historical training curves and weights](../confirmation_drift/fits/)

The forecast file was committed before entering the later trial estimate into the scoring directory. At prediction time only the earlier effect, published target interval width and frozen historical distributions are used. These are forecasts of a reported estimate conditional on its precision. They cannot predict an individual’s outcome. All underlying trials were already public. From the repository root in the treatment research environment, run the following commands.

```sh
python -B research/verify_formulation.py --check-pypi
python -B research/replay_treatment.py
```
