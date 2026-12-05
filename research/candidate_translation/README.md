# Which Alzheimer’s screen candidates have a path to a patient outcome?

Bromocriptine mesylate, a directly tested compound from the original screen, has reached a randomized trial in genetically confirmed PSEN1 Alzheimer’s disease. The three highest-ranked marketed candidates still lack a matched dendrite-rescue measurement in the v17 assay data. Retain their ranks as experimental nominations. Follow the bromocriptine trial for the decision about preserving cognition in this specific population. [Marketed ranks](../../paper_watch/drug_screen/amyloid_model/identity_checked_market.csv) · [Trial registry](https://clinicaltrials.gov/study/NCT04413344)

## What happened to the directly tested compound?

At 2 µM, bromocriptine reduced Aβ42 to 56.0% of vehicle and surviving-cell count to 78.7%, below the screen’s 90% survival cutoff. At 1 µM, Aβ42 was 63.2% of vehicle and the Aβ42/Aβ40 ratio was 64.0%. The lower-dose table has no survival measurement. The two screens used different clones from one donor. A replicated amyloid signal at a tolerated free brain exposure with preserved neuronal function remains an open question. [Screen measurements](../../paper_watch/drug_screen/amyloid/parent_results.csv) · [Concentrations and thresholds](../../paper_watch/drug_screen/amyloid/PROTOCOL.md)

All eight REBRAnD participants completed the first 20 weeks. The investigators provided the following directional counts for the blinded comparison. The calculated intervals use Newcombe’s independent-arm score method. A one-point decline and a larger decline both count as one event. These counts cannot recover the mean treatment effect on either scale. [Investigator results, June 2022](https://www.kuhp.kyoto-u.ac.jp/press/20220630_01.html) · [Protocol](https://doi.org/10.1136/bmjopen-2021-051343)

| Worsening at 20 weeks | Bromocriptine | Placebo | Difference in percentage points (95% interval) |
| --- | ---: | ---: | ---: |
| Cognitive score fell (SIB-J) | 1/5 | 2/3 | −46.7 (−78.4 to +15.9) |
| Neuropsychiatric symptoms increased (NPI) | 0/5 | 1/3 | −33.3 (−79.2 to +17.9) |

Vomiting and dizziness occurred. One treated participant and two placebo participants subsequently failed to complete follow-up because of progression. The 2026 conference abstract describes the same trial. Count its patients once. The phase 2/3 REBRAnD2 trial targets 24 participants, 12 per arm, with SIB-J as its primary outcome. The blinded score difference, functional outcomes, withdrawals and adverse events are the decision-changing observations. These small early counts leave efficacy unresolved, including for sporadic Alzheimer’s disease. [Investigator results](https://www.kuhp.kyoto-u.ac.jp/press/20220630_01.html) · [Conference abstract](https://doi.org/10.1016/j.neurot.2026.e00989) · [REBRAnD2 registry](https://jrct.mhlw.go.jp/latest-detail/jRCT2041250040) · [Sponsor and university trial description](https://www.cira.kyoto-u.ac.jp/j/pressrelease/news/250603-140000.html)

## What would change a marketed candidate’s rank?

| Reviewed rank | Ingredient | Evidence and decision |
| ---: | --- | --- |
| 1 | Balsalazide disodium | Betamipron supplied its only positive vote. Oral balsalazide is cleaved in the colon. Ten healthy volunteers excreted 65% of a single dose in feces as cleavage products and metabolites. Measure the parent and active species separately before comparing free brain exposure with direct neuronal activity. [Product pharmacokinetics](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=f12ffa32-d14b-e9d9-e957-2ef08b64e8b4) |
| 2 | Benznidazole | Nialamide supplied its positive vote and failed the lower-dose retest. In a human CNS infection series, 3 of 6 CSF samples contained detectable parent, all under 1 µg/mL. Disease context and unbound neuronal exposure limit transfer. The candidate needs its own neuronal dose-response and viability data. [CSF study](https://doi.org/10.1128/AAC.01922-20) |
| 3 | Isocarboxazid | The same nialamide vote underlies this rank. The oral MAOI has CNS activity and carries serious food and drug interaction risks including hypertensive crisis. Direct effects on neuronal function at a tolerated exposure would change the experimental decision. [Prescribing information](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=95fde749-44ad-4668-86c4-0ff17bca0074) |

The published chemical-neighbor ranking and the Unified v17 dendrite-to-synapse model predict different endpoints. The latter requires a dendrite-rescue measurement. An amyloid ratio, a CSF concentration and a prescription indication each measure something else. [Original voting evidence](../../paper_watch/drug_screen/amyloid/model_supported.csv) · [Held-out synapse forecasts and ridge comparison](../functional_transfer/README.md)

## Reproduce the comparison

This retrospective audit used sources checked on December 5, 2026. It starts from the nominated catalog rows in the pinned source table. It compares their exact recorded names, ignoring case, with every development and held-out identity in the functional assay. The panel was chosen for this review. It does not estimate predictive performance across the full catalog. A missing match means that the archived model inputs contain no such record. Each clinical contrast retains its population, endpoint and comparator in the source report. Rounded arm rates yield approximate differences. Blank denominators identify published summary measures and are never used as patient counts. [Panel and source digest](panel.json) · [Arm values and primary sources](clinical.csv) · [Calculated contrasts and matching assay rows](audit.json)

From the repository root, use the pinned environment in [the v17 requirements](../patient_outcomes/requirements.txt) and run the commands below. The first replays both ALZ Unified v17 settings and both seeds with ParticleGAN 0.16.2. The second verifies the formulation and checkpoint input digests and rebuilds the clinical contrasts offline.

```sh
python -B research/functional_transfer/reproduce.py
python -B research/candidate_translation/audit.py
git diff --exit-code -- research/functional_transfer research/candidate_translation
```
