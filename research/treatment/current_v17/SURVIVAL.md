# Can we tell when fewer cells might explain lower amyloid?

**We found a warning worth checking.** In 121 compounds from other chemical families, the rule flagged nine. All nine looked encouraging on two amyloid measurements. All nine also had low survival, seven below half of control. A different cell test in another lab gave a much weaker warning. We would ask for direct cell counts before interpreting these results.

![Seven of nine flagged compounds had survival below half of control. Two of the other 112 also did. A different laboratory found a smaller change.](../../../docs/survival-check.svg)

## What changed for the drug search?

In these 121 compounds, 20 passed the amyloid measurements alone. **Only methiothepin maleate also passed the survival check.** At 2 µM, Aβ42 fell 21%, the ratio to Aβ40 fell 14% and the survival reading was 98% of control. The peptide result [repeated at 1 µM](../../../paper_watch/drug_screen/amyloid/README.md) without a survival result at that level. Only one of two tau scores cleared the cutoff at 5 µM (−2.68 and −0.37). We have no measured improvement in neuron function, memory, everyday tasks or evidence here of a tolerable active brain concentration. We would keep this as a comparison for a further cell test.

**What to ask next.** Does an apparent drop in amyloid persist per living neuron, with unchanged counts and preserved function, at an exposure plausible for the human brain? The nine flagged compounds all failed the first survival check. We cannot tell from these measurements whether losing cells explains their entire response. Do not infer clinical harm from these screens.

## How we tested the warning

We started with [eight observations in just three chemical families](THREE.md). We could compare **210 additional compounds** by removing the need for an airway measurement. We held back the 89 related to the earlier group from our main check. This left 121 in 92 other families. We [saved the alerts](https://github.com/difflabai/alz-perturb-gan/blob/f5605260edc8aa6b75ec3d01f8ee668788480b49/research/treatment/current_v17/survival/alerts.csv) before joining the survival results. The earlier studies had already used the individual screens. This is a retrospective test.

* A **bone warning** meant more than 30% inhibition of ATP, a marker of cell energy, in any measured position at 2.5 µM.
* A **neuron warning** meant ATP below −1 on a standardized scale in either repeat at 5 µM.
* We then looked up survival in a [different neuron experiment](https://pubmed.ncbi.nlm.nih.gov/29166618/) at 2 µM. The original amyloid test required at least 20% lower Aβ42, no rise in Aβ42 relative to Aβ40 and survival at least 90% of control. We had noticed unusually low readings in the original group. We set **below half** as the primary warning outcome [before comparing the additional families](SURVIVAL_PLAN.md). All survival observations came from the same donor.

| What would we flag? | Alerts | Survival below half | Below 90% | Below half, missed |
|---|---:|---:|---:|---:|
| Any bone warning | 16 | 8 | 13 | 1 |
| Any neuron warning | 20 | 7 | 12 | 2 |
| Both required | **9** | **7** | **9** | **2** |

Both warnings together caught seven very low readings from six chemical families. The fraction below half was **78% versus 2%** (7/9 versus 2/112), a difference of 76 percentage points. The 95% range was 47 to 99 points using 9,996 valid draws out of 10,000 whole-family resamples. The range covers variation across these families, with one donor. The stricter identity comparison kept six of eight. The combined rule missed ancitabine hydrochloride and mitomycin C. The broader bone rule caught mitomycin C too. Counts in A549 lung cells were available for only 28 of 121 and missed seven very low cases through missing data.

Five of the nine also looked promising on both tau measurements. Across all 739 compounds with a bone result, 15 of 17 with both warnings fell below half survival. Six more of the 317 missing bone results had survival below half. We keep missing comparisons visible.

## A different laboratory found a smaller effect

We matched names to [another laboratory’s selected compounds](https://pmc.ncbi.nlm.nih.gov/articles/PMC4302729/). It measured metabolism with MTT in NCRM-1 neurons at 10 µM over 24 hours. Only four of the 17 flagged compounds were among the 14 direct name matches. They came from four families. We [fixed the match](https://github.com/difflabai/alz-perturb-gan/blob/420050a68e09f783b53e6a0a1b91eaab102f6979/research/treatment/current_v17/survival/external_names.csv) before reading this comparison.

| Both warnings | First neuron survival, % of control | Other lab, reported % toxicity |
|---|---:|---:|
| Mebendazole | 40.8 | 5.9 |
| Colchicine | 47.9 | 10.0 |
| Ouabain | 47.4 | 39.8 |
| Digoxin | 59.9 | 35.3 |

We required two families above 50% toxicity in the second lab. **None crossed 50%.** Two crossed the secondary 30% cutoff. The two tests measure different things at different exposures. Three of the four had readings above 50% toxicity in that lab’s undifferentiated stem cells and two in astrocytes. Of five other direct matches with known warning status, none crossed 30% in neurons. The remaining five lacked bone results. The only reading above 50% in neurons among all 14 came from that last group. Seven extra matches allowing variants or missing salt information added no flagged examples. Neither experiment establishes safety. The second panel was selected using other tests and commercial availability, so the result cannot estimate how often this occurs in patients or across medicines.

## Did ParticleGAN predict this?

The combined warning uses **two actual measurements**. We checked the earlier ParticleGAN and CellGemma lists separately. Those models searched for warnings in individual tissues. In the 20 bone picks, five had survival below half, nine did not and six lacked a survival result. In the neuron picks the counts were five, eight and seven. In the airway picks the counts were one, thirteen and six. These lists can overlap. They are a check on the earlier 529, outside the test of the new families.

[All measured values](survival/outcomes.csv) · [Counts and uncertainty](survival/tests.csv) · [Disagreements](survival/overlap.csv) · [Existing predictions](survival/earlier.csv) · [External measurements](survival/external_check.csv) · [External plan](SURVIVAL_OTHER_PLAN.md)

<details><summary>Reproduce the checks</summary>

Set LUNG, BONE and NEURON to the three checkouts described in [the shared study](THREE.md), using this revision for Alzheimer’s. Use a copy of the [published workbook](https://ars.els-cdn.com/content/image/1-s2.0-S0161813X14001752-mmc3.xlsx) to verify the extraction. Its tab labelled Supp Table 4 contains the neuron column. The 2,000 names elsewhere in the workbook have no such results.

```sh
export PYTHONPATH=..:../trial_effects
python survival_base.py --check
python survival_eval.py --check
python survival_other.py --check
python survival_chart.py --check
python -m unittest test_survival
python survival_other.py /path/to/workbook.xlsx --check
```

</details>
