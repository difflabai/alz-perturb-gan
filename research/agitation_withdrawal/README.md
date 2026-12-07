# Starting and continuing dextromethorphan–bupropion for Alzheimer’s agitation

The two five-week ADVANCE trials gave different estimates of the improvement when starting dextromethorphan–bupropion (Auvelity). Once a patient had tolerated the drug and sustained a clinical response, the ACCORD-2 withdrawal trial found a clear difference: continuing treatment gave about **3.2 additional weeks before a first agitation relapse, averaged over the next 24 weeks**, compared with switching to placebo. The population and starting point matter for discussions with patients and caregivers. [FDA label, sections 1.2 and 14.2](https://www.accessdata.fda.gov/drugsatfda_docs/label/2026/215430Orig1s022lbl.pdf#page=30)

## Starting treatment

ADVANCE-1 and ADVANCE-2 enrolled adults with agitation attributed to probable Alzheimer’s disease. Both trials assigned extended-release dextromethorphan–bupropion or placebo for five weeks. ADVANCE-1 also included 49 people on bupropion alone. The later trial excluded prior participation in an AXS-05 trial. The Cohen–Mansfield Agitation Inventory (CMAI) measures how frequently 29 behaviors occur. A decrease reflects less frequent agitation. [ADVANCE-1 results](https://clinicaltrials.gov/study/NCT03226522?tab=results) · [ADVANCE-2 results](https://clinicaltrials.gov/study/NCT05557409?tab=results) · [ADVANCE-2 eligibility, criterion 23](https://cdn.clinicaltrials.gov/large-docs/09/NCT05557409/Prot_SAP_000.pdf)

| Trial | Mean five-week CMAI change, drug vs placebo | People with reported nonserious dizziness or somnolence, drug vs placebo |
| --- | --- | --- |
| ADVANCE-1 | −15.4 vs −11.5 in the registry (p=0.010) | 13–23 of 159 vs 5–10 of 158 |
| ADVANCE-2 | −13.85 vs −12.77 (p=0.407) | 18/204 (8.8%) vs 8/204 (3.9%) |

The FDA’s ADVANCE-1 analysis estimates a 3.3-point greater improvement with the drug (95% CI 0.8 to 5.8). The registry instead gives a 3.9-point difference from its reported group means. The larger ADVANCE-2 trial found a 1.08-point difference. Short-term improvement in an individual can also occur with placebo. The five-week trials do not establish preservation of memory or independence. [FDA efficacy table](https://www.accessdata.fda.gov/drugsatfda_docs/label/2026/215430Orig1s022lbl.pdf#page=30) · [Registry measurements](sources)

In ADVANCE-2 the absolute excess of people reporting either symptom was 4.9 percentage points (95% score interval 0.1 to 10.0). The table lists three nonserious events. On treatment, counts for dizziness (12), somnolence (6) and headache (9) sum to the number with any listed event (27). On placebo, the corresponding counts (3, 5 and 7) sum to 15. These totals establish that the listed events affected different people in each arm. ADVANCE-1 reports seven terms and allows overlap. Every compatible allocation gives an observed excess of 1.8 to 11.3 points. The envelope of the sampling intervals is wider, −4.1 to +17.9 points. The first trial collected events up to 30 days after the last study visit and listed terms at a 5% threshold. The second collected treatment-emergent events through seven days after the last dose and used a 3% listing threshold. [ClinicalTrials.gov event-table definitions](https://cdn.clinicaltrials.gov/documents/data-prep-checklist-ae.pdf#page=2) · [Counts and intervals](results.json)

The FDA label uses broader categories that include vertigo and balance disorder with dizziness and hypersomnia with somnolence. It reports dizziness in 9% versus 3% and somnolence in 8% versus 4% in ADVANCE-1. These broader categories are relevant to monitoring unsteadiness or drowsiness after initiation. The label also identifies seizure risk, blood pressure and drug interactions, and limits use to scheduled treatment. The registry tables do not link an individual’s benefit to their adverse symptoms. [Prescribing information, sections 1, 5 and 6](https://www.accessdata.fda.gov/drugsatfda_docs/label/2026/215430Orig1s022lbl.pdf#page=12)

## Continuing after a sustained response

In ACCORD-2, sustained response required at least five points of CMAI improvement and global improvement maintained for at least four weeks. Responders were randomized to continue or switch to placebo. Relapse required sustained worsening on the agitation inventory or hospitalization or institutionalization because of agitation. The sponsor reported relapse in 8.4% of 83 continuing treatment versus 28.6% of 84 switching to placebo, corresponding to 7 vs 24 participants. The crude difference was 20.1 percentage points (95% score interval 8.4 to 31.4). The FDA Kaplan–Meier curve accounts for censoring and gives approximately 9.6% vs 31.5% by week 24. At that point 54 and 39 participants respectively remained at risk. [FDA definition and Figure 5](https://www.accessdata.fda.gov/drugsatfda_docs/label/2026/215430Orig1s022lbl.pdf#page=32) · [Trial sponsor’s report filed with the SEC](https://www.sec.gov/Archives/edgar/data/1579428/000095017024140949/axsm-ex99_1.htm)

We integrated relapse-free survival to week 24 in an exploratory reading of the FDA plot. The mean time before first relapse, restricted to that period, was about 22.6 weeks on continued treatment versus 19.3 after switching. Line thickness and gaps in the dashed curve allow an advantage of 3.09–3.36 weeks. This range measures reading precision. Sampling uncertainty requires separate estimation. The endpoint counts time up to a relapse, even if someone later recovered. It does not measure symptom-free days. [Curve extraction and estimates](withdrawal.json)

ACCORD-1 randomized 108 of 178 open-label participants after stabilization and reported relapse rates of 7.5% and 25.9%. ACCORD-2 accepted people from ACCORD-1 or ADVANCE-2. Its registry lists 456 enrolled overall, the sponsor reports 295 assessed for open-label efficacy, and 167 sustained responders entered randomized withdrawal. These denominators describe different stages. The number of people randomized in both withdrawal studies is unavailable, so the two results cannot establish independent replication. The continuation estimate applies to people who have already responded. [ACCORD-1 investigators](https://pmc.ncbi.nlm.nih.gov/articles/PMC11712570/) · [ACCORD-2 eligibility](https://clinicaltrials.gov/study/NCT04947553) · [Sponsor's flow description](https://www.sec.gov/Archives/edgar/data/1579428/000095017024140949/axsm-ex99_1.htm)

## What the model predicted

Eight ParticleGAN 0.16.2 fits used the unchanged ALZ formulation. Each model learned the two symptom frequencies for drug and placebo in one initiation trial. The other trial supplied the evaluation patients. Dizziness and somnolence are two measurements on the same people. The model had no participant-level symptom pairings. [Training data](sources) · [Forecasts](fits)

The ADVANCE-1-trained primary model predicted **1.46% for each symptom in each arm** of ADVANCE-2. Even if all predicted cases occurred in different people, the highest compatible combined drug risk was 2.93%. The observed risk was 8.82%. Simply transferring the middle of the first study’s feasible combined-risk interval predicted 11.32% on drug and 4.75% on placebo. This illustrates why a marginal score can appear favorable while missing a treatment tradeoff. [All joint-risk ranges, independence sensitivity and scores](results.json)

| Forecast | Held ADVANCE-2 marginal Brier error | Held ADVANCE-1 marginal Brier error |
| --- | ---: | ---: |
| ParticleGAN primary | 0.03114 | 0.05205 |
| ParticleGAN challenger | 0.03150 | 0.05205 |
| Other trial’s arm-specific frequencies | 0.03135 | 0.04966 |
| Other trial’s pooled-arm frequencies | 0.03132 | 0.04982 |

Lower scores are better. The primary model slightly improved the average symptom score in the forward direction and predicted no difference in risk between drug and placebo. In the reverse direction it predicted zero for both symptoms. The trials give a more defensible basis for discussing observed changes in agitation alongside unsteadiness and somnolence, and for reassessing continued benefit in documented responders.

## Reproduction

Download the two ClinicalTrials.gov API records as `NCT03226522.json` and `NCT05557409.json` into one directory, and the cited October 2026 FDA label as a PDF. From this analysis directory run the checks below with Poppler, Pillow and the pinned model dependencies. Each fit checks the latest PyPI wheel, the installed Python sources and the ALZ settings. A replay checks generator, critic and prior weights as well as 4,096 draws per condition. All eight runs used 3,000 updates. [Protocol](PROTOCOL.md) · [ALZ settings](../replication_priorities/inputs/formulation.json) · [Model dependencies](../replication_priorities/risk_readout/requirements.txt)

```sh
python extract.py /path/to/registry_records
python withdrawal.py /path/to/215430Orig1s022lbl.pdf
for trial in advance1 advance2; do
  for variant in primary challenger; do
    for seed in 22 251; do
      python fit.py "$trial" "$variant" "$seed" || exit 1
    done
  done
done
python evaluate.py
```
