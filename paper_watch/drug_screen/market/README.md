# Which marketed drugs does our Alzheimer’s neuron model pick?

**The model produced a ranked list, but none of the 401 previously unseen drugs cleared its threshold.** The strongest finding came from the measured data. Among 402 marketed drugs with an exact chemical match in the training panel, four repeatedly lowered phosphorylated tau while retaining the required ATP signal. All four were statins. Atorvastatin and fluvastatin passed again in a later cell assay. These results give us a specific way to test whether changing tau helps neurons keep working. We have no evidence from this screen that any pick preserves memory or independence.

## The five drugs the network ranked highest

We started with the FDA’s U.S. list of marketed single-ingredient oral drugs. We gave the existing network each drug’s chemical structure. It had learned from a public experiment that measured two things twice in neurons derived from one person with familial Alzheimer’s disease. One was the fraction of tau carrying a particular phosphate group, the other was ATP, a measure of cellular energy. We froze the selection and ranking rules before scoring. Published Alzheimer’s outcomes and drug indications were never inputs. [Protocol](PROTOCOL.md) · [Training data and model](../README.md) · [FDA registry](https://open.fda.gov/data/orangebook/)

| Rank | Drug | Predicted tau | Predicted ATP | What the model expected |
| ---: | --- | ---: | ---: | --- |
| 1 | Eliglustat | −1.86 | −1.19 | Missed both cutoffs |
| 2 | Letermovir | −1.65 | +0.15 | Missed the tau cutoff |
| 3 | Atrasentan | −1.62 | +0.59 | Missed the tau cutoff |
| 4 | Pitavastatin | −1.75 | −1.72 | Missed both cutoffs |
| 5 | Maralixibat | −1.21 | −0.83 | Missed the tau cutoff |

These are the five highest-ranked drugs among 319 whose structures had no direct chemical-family link to training. Values are predicted standardized assay readings for the worse replicate of each measurement. A hit requires tau below −2 and ATP at least −1. The smaller distance to those thresholds determines rank, so a drug can lower predicted tau more and still rank lower if predicted ATP falls too far. The simpler five-neighbor calculation also placed all five below the joint threshold. None of the five had a matched outcome in the separate archive of neuron growth and toxicity hits. Their effects on neuronal connections are unknown. [All 401 predictions](predictions.csv) · [Independent morphology check](neurite_audit.json)

## What the measured drugs tell us

| Drug | Original two measurements | Later two measurements |
| --- | --- | --- |
| Atorvastatin | Passed both | Passed both |
| Fluvastatin | Passed both | Passed both |
| Simvastatin | Passed both | Missed the joint rule |
| Lovastatin | Passed both | No matched result |

The statin pattern emerged after we inspected the results. Four of the six marketed statins with exact training matches passed the original test. Pravastatin and rosuvastatin missed it. None of the other 396 exact-market matches passed. The later measurements came from a selected subset in the same research program. They test whether the cell signal repeats. They do not establish protection across donors or brain exposure in people. In our separate analysis of the original cell data, atorvastatin reduced astrocyte ATP to about 44% of control at the concentration where neuronal phosphorylated tau fell by half. That gives us a reason to measure what happens to neighboring cells even when neuronal tau and ATP look favorable. [All measured hits](measured_hits.csv) · [Cell-type comparison](../../treatment_harms/README.md) · [Statin class membership](https://atcddd.fhi.no/atc_ddd_index/?code=C10AA&showdescription=no)

The network also picked **efavirenz** first among 80 marketed drugs in its held-out fold. Its measured ATP cleared the rule, but its worse tau reading was −0.36. Across all five folds, taking each method’s first marketed pick recovered **0 of 5** for the network, **0 of 5** for ridge regression and **1 of 5** for the five-neighbor method, which picked fluvastatin. Random picks with the same fold sizes would average 0.047 hits. These five selections are too few to establish superiority of any method. In the larger original comparison across all compounds, the network recovered one actual hit in 50 picks. [Marketed backtest](held_out_picks.csv) · [Original validation](../README.md)

## The experiment this changes

Pitavastatin makes the disagreement testable. It belongs to the same drug class as the four measured hits, yet its structure cleared the frozen novelty filter and the network predicts it will miss both cutoffs. Compare it blind with fluvastatin, which repeatedly passed, and pravastatin, which missed. The question is whether any of them preserves neuronal branches and electrical signaling across independent donors while sparing astrocytes, at free drug exposures achievable in the human brain. Measure injured and untreated reference cultures alongside them. An improvement in tau accompanied by worse signaling or loss of branches would argue against advancing the drug. Where brain exposure is unknown, a culture result can establish an active range and the exposure measurement needed next.

## Coverage and replay

The December 2, 2026 Orange Book contained 15,865 qualifying product records and 953 distinct ingredient names. Exact-name PubChem lookups and the structural rules yielded 852 ingredients representing 826 unique parent molecules. The exclusions were 20 missing or ambiguous identities, 67 without one organic parent under the original pipeline, and 14 above the 900 Da limit. The 826 comprised 402 exact training parents, 23 matching training connectivity, 82 unseen close analogs and 319 without a direct family link. The 82 analogs also yielded zero predicted passes. Registry listing establishes U.S. marketing status as of that snapshot. Local stock, brain delivery and tolerability for Alzheimer’s treatment were outside the screen. [Registry snapshot](registry.json) · [Product and chemical identifiers](ingredients.csv) · [All eligibility decisions](identity_audit.csv) · [Model and data hashes](screen.json)

After ranking, we checked all 401 predictions against three archived, independently generated tables of reported human-neuron morphology and toxicity hits. Four of the 401 had a matched entry. One of those four, prochlorperazine, ranked first in the separate analog group and appeared twice for increased growth of developing neurites. Those measurements do not establish protection against Alzheimer’s injury. Two other matched drugs were flagged for toxicity and one for growth inhibition. Unlisted outcomes remain unknown. [Matched source rows](neurite_matches.csv) · [Coverage by group](neurite_audit.json)

Run from the repository root with the drug-screen Python dependencies installed. The ranking replays offline from the committed identity snapshot and existing checkpoint.

```bash
python paper_watch/drug_screen/market_screen.py
python -m pytest paper_watch/drug_screen/test_market_screen.py
```

To recreate the morphology audit, pass the directory containing the three original neurite workbooks. The parser verifies their hashes. To rebuild the identity snapshot, supply the pinned Orange Book archive and an empty cache directory to the registry script. PubChem lookups in that step are live and can change. [Morphology audit code](../market_neurites.py) · [Original workbook sources](../README.md) · [Registry snapshot builder](../market_registry.py)
