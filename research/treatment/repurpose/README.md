# What our Alzheimer’s search found

**No drug passed both lab checks.** Of **193 medicines**, only 10 had enough data. All 10 fell short. We still need more information for 183. [Current lab evidence](../README.md#did-the-lab-screen-find-a-lead)

[Search all 193 medicines](https://difflabai.github.io/alz-perturb-gan/#medicines) · [Product IDs and routes](products.csv) · [Original measurements and ranks](assays.csv)

This page describes the original 172-medicine model test. The wider search includes 21 more medicines that lacked a result at the level needed for ranking.

## The neuron check

We looked for RNA changes opposing the difference between postmortem cortical neurons from 294 people with Alzheimer’s and 246 controls. The drug measurements used neural progenitor cells at 10 µM. Trazodone ranked third and first. Its measured score of 0.061 exceeded our 0.05228 cutoff. Two unrelated cell lines averaged 0.063, so this signal may be a general response.

Of 172 listed medicines, 18 passed on RNA. We matched 109 of the 172 to [a different screen](https://pubmed.ncbi.nlm.nih.gov/29166618/) using human cortical neurons derived from one donor with a familial mutation. Eight of the RNA hits had neuron data. None passed the [three-part test](../../../paper_watch/drug_screen/amyloid_model/PROTOCOL.md) at 2 µM. We required Aβ42 at most 80% of control, the Aβ42/Aβ40 ratio at most 100%, and a cell count at least 90%.

| RNA hit | Aβ42 vs control | Aβ42/Aβ40 vs control | Cell count vs control |
| --- | ---: | ---: | ---: |
| Irbesartan | 82.6% | 85.4% | 96.9% |
| Hydroxychloroquine | 84.1% | 108.3% | 84.4% |
| Donepezil | 84.5% | 80.5% | 95.7% |
| Metformin | 89.2% | 96.9% | 95.9% |
| Trazodone | 93.7% | 104.4% | 106.6% |
| Venlafaxine | 94.7% | 94.4% | 98.6% |
| Metoprolol | 100.4% | 102.0% | 88.5% |
| Acamprosate | 135.9% | 128.3% | 98.8% |

[Matched data](views.csv.gz) · [Original table](../../../paper_watch/drug_screen/amyloid/primary.csv) · [Structure matching](FOLLOWUP.md)

**[Trifluoperazine](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=f789e8f4-7ed2-4cac-b1b1-5068690cd0ed)** was the only joint hit in 109 matches. It reached 65.7% Aβ42, 96.1% for the ratio and 96.9% on cell count. It failed the RNA test and ranked 48th and 133rd. Its label warns of increased mortality in older people with dementia-related psychosis. It is useful here as an example of disagreement between screens. This test also cannot assess established symptomatic effects such as [donepezil’s indication](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=76bf638e-dbde-418e-8977-1caf009990bc).

We found target and action records for 154 of 172 medicines in [Open Targets](https://platform-docs.opentargets.org/drug). Only 16 medicines had a lower RNA test. That left too little evidence to judge a shared mechanism at two concentrations. [All annotations](mechanisms.csv) · [Counts by target](target_counts.csv)

## Exposure and harm

- **[Trazodone](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=b617348c-cb19-45df-b313-4ea6af6f1dda)** had only a 10 µM measurement in this neural progenitor panel. That is about 28 times the [systemic unbound peak estimate](assays.csv) of 0.3542 µM. No brain concentration follows from that comparison. Fainting and low blood pressure on standing are relevant safety concerns.
- **[Decitabine](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=358764ca-4c69-d516-af0c-bf8a348d26ca)** ranked first and second but missed the prespecified 10 µM test. In the LJP008 series it passed at 1.11 and 3.33 µM. The same levels changed the [bone study’s RNA signal](https://github.com/difflabai/osteoporosis-perturb-gan/tree/main/research/treatment/repurpose). That overlap weakens a claim specific to neurons. Both levels exceed one labeled mean total plasma peak of 0.64 µM and the label warns of potentially fatal bone marrow suppression.
- **[Pazopanib](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=16c5df52-0031-034d-e063-6294a90a1717)** showed a similar intermediate-concentration pattern. This was the only other drug with a pair of RNA and growth passes among 142 adjacent pairs in 31 medicines. More than 99% plasma binding and serious liver toxicity argue against treating the cell readings as an actionable lead. [All series](series.csv.gz)

Only 16 medicines had the 1–1.2 µM measurement. None passed there and at 10 µM. Only four had two observations within a known free plasma estimate. None passed both. Missing exposure or amyloid data leave open questions.

## Do lower readings hold up?

Only 11 medicines had any measurements within the free plasma reference. Of 25 such concentrations, three passed both RNA and growth checks. **Idelalisib** at 0.04 µM had only one series nearby. One of two series passed for **olaparib** at about 0.04 µM. One of three passed for **vorinostat** near 0.37 µM.

The ParticleGAN reconstruction of the neuron pattern retained the first two readings. Vorinostat fell from 0.0583 to 0.0482, below the RNA threshold. ParticleGAN ranked it 13th and third, yet the main concentration raised a growth warning and the prespecified lower concentration missed. None of these three medicines had a matching amyloid result in the neuron comparison.

We compared nearby concentrations across experiment series. We required at least two series, with every reading passing on RNA and growth. None qualified, using a factor of 1.10 or either sensitivity check at 1.05 and 1.20. A missing repeat leaves the result open. A conflicting repeat reduces confidence. These are exploratory checks.

[Every concentration within the reference](in_range.csv) · [Nearby readings](nearby.csv) · [Individual series](series.csv.gz) · [Comparison rules](FOLLOWUP.md)

## What about neurons and supporting cells?

We matched the 172 listed medicines to the 225 compounds in our [earlier model comparison](../feedback/within/README.md). **Seven matched. None passed the main RNA test.** One of the seven, **alfuzosin**, met the neuron and supporting-cell count criteria in two of three later runs of a [rat cell screen](https://doi.org/10.1016/j.isci.2024.109454). Neither passing run held up when we required it to pass after leaving out each pair of plates in turn. The RNA lists put it 167th and 164th.

In the separate human neuron test, alfuzosin reached 73.5% of control for Aβ42 and 89.2% for the ratio. The **cell count was 88.3%**, below the 90% minimum. The record uses the [synonym ALFLUZOSIN](https://pubchem.ncbi.nlm.nih.gov/compound/2092). We checked the [original mapping](../../../paper_watch/drug_screen/amyloid/identities.csv) and matched the full parent structure.

Exposure also argues against advancing the drug. The 1 µM rat cell measurement was about 29 times the [mean total plasma peak for one labeled product](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=0fb9f3ab-45d1-405e-a14e-4cb4b1a28c55). Free brain exposure remains unknown. The different results are a reason to check cell function alongside RNA in future searches.

[All seven matches](other_cells.csv) · [Plate results](../glia/stability.csv) · [Exposure calculation](../glia/exposure.csv) · [Earlier decisions](../feedback/within/development.csv)

## What would change the decision?

Require a functional effect in viable mature neurons from more donors, at plausible unbound brain exposure, with a safety margin. Memory and everyday function require separate clinical evidence.

## What ParticleGAN did

A model trained on drug responses in two other cell lines found **five of ten** RNA hits. ParticleGAN found **one of ten**, then **two of ten**. The lists shared five medicines. Replacing the generated profiles with measured ones preserved all ten choices each time.

We used [ParticleGAN 0.18.1](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.18.1) twice.

1. **Represent cells.** We trained on groups of donors and checked the generated profiles at three points in training. All 18 [comparisons](refits.csv) reproduced the profiles from our earlier study. That let us reuse [CellGemma](https://huggingface.co/google/cellgemma-e4b) outputs for those exact inputs. We also tried measured profiles and drug descriptions alone. Simulated cells add no donors.
2. **Combine evidence.** We gave our models 16 ways to score a drug using chemical structure, our assay networks, CellGemma and measured responses in two other cell lines. We kept the best 24 of 64 weight combinations on development drugs. ParticleGAN learned from those examples and proposed new combinations over 1,200 steps. We chose a rule on separate development families, then used it to rank the listed medicines.

We kept all 153 listed chemical families and all families with an earlier approval record out of response training. That left 171 development compounds. We saved [ten choices per method](../../rounds/2026-12-15-products/picks.json) before opening the comparison. Some compounds featured in earlier analyses or may have been seen in pretraining. This is a retrospective test.

[All 33 lists scored](performance.csv) · [Drug rankings](rankings.csv) · [Inputs](inputs.csv) · [Training history](search.csv) · [Weights](weights.csv) · [Full results](results.json)

## What the scores mean

- **Listed.** We matched 172 ingredients by name or parent compound to single-ingredient human products in [Canada](https://www.canada.ca/en/health-canada/services/drugs-health-products/drug-products/drug-product-database/extracts.html) or the [US](https://www.fda.gov/drugs/drug-approvals-and-databases/national-drug-code-directory) with comparable drug measurements. These December 2026 listings cannot establish local stock, exact formulation or suitability. Coverage outside these two countries is unknown.
- **RNA.** The score measures how closely [measured gene activity](https://pmc.ncbi.nlm.nih.gov/articles/PMC5990023/) points opposite the study pattern. The main test uses 10 µM for 24 hours. The cutoff here was about 0.05228. We required a score above both 0.05 and the 90th percentile on development drugs. This is a similarity score, with no direct interpretation as a percentage of recovery.
- **Exposure.** We checked two concentrations at or below the [estimated free plasma peak](https://www.nature.com/articles/s41467-023-40064-9), then looked for at least 80% of control in a separate [growth assay](https://depmap.org/repurposing/) at nearby levels. Concentrations reaching the relevant tissue could differ. Missing measurements remain unknown.

[Study rules](PROTOCOL.md) · [Exploratory checks](FOLLOWUP.md) · [How to reproduce this](REPLAY.md) · [Back to the report](../../../RESEARCH.md)
