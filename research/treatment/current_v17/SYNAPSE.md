# Did our five picks protect brain cells?

**We don’t have a confirmed hit.** We combined the chemical properties of drugs with responses predicted by Google CellGemma and ParticleGAN. In one study, **resveratrol** ranked third of 52. It passed in one type of culture. The other result is missing. Even the first pass required about **6,300 times** the average amount of the parent drug per milliliter of spinal fluid in a human trial.

**Decision** · Do not advance any of these five on these results. If we revisit resveratrol, distinguish the parent from the compounds people make from it. The decisive evidence would be preservation of human neuron function and health at measured, tolerable brain exposures, followed by evidence on memory or daily function in people.

![Our five picks have eight missing results out of ten. In a second disease model the highest ranked positive came sixth.](../../../docs/synapse.svg)

## What would two passes mean?

[Bassil and colleagues](https://www.nature.com/articles/s41467-021-25344-6) studied protection from amyloid injury in human cell cultures with and without microglia. We required preservation of **both neuron branches and connections**. We counted a pass when both measures avoided at least 30% of the loss and neither the axon marker nor the neuron count, when reported, got worse. Treatment preceded injury. A pass cannot establish repair or tell us whether neurons still communicate normally.

At our fixed 12.5 µM comparison, the authors reported results selectively. We checked [the original table, page 23](https://pmc-oa-opendata.s3.amazonaws.com/PMC8410795.1/41467_2021_25344_MOESM1_ESM.pdf#page=23). Among 52 molecules, **only three** had both readings, all three missed, and 10 others missed in one culture. Of the 39 left open, 11 had a pass in one culture and 28 had neither reading. Treating every blank as a failure would hide the central problem.

| What we ranked | Passed | Missed | Unknown |
| --- | ---: | ---: | ---: |
| Without microglia | 1 | 5 | 46 |
| With microglia | 12 | 9 | 31 |
| Required both | 0 | 13 | 39 |
| Combined model’s first five, required both | 0 | 0 | 5 |
| Same model using measured tissue | 0 | 1 | 4 |
| Chemistry alone | 0 | 2 | 3 |

The publication allowed a gain on one marker. That would count five additional passes without microglia and nine with them. We kept [our rule](SYNAPSE_PLAN.md) and checked what happened at other concentrations separately.

## Did joining the models help?

| Rank among 52, lower is better | Luteolin | Resveratrol | GNE-3511 |
| --- | ---: | ---: | ---: |
| Chemistry alone | 2 | 16 | 39 |
| CellGemma with measured tissue | 37 | 5 | 1 |
| CellGemma with ParticleGAN tissue | 29 | 2 | 1 |
| Add chemistry to measured tissue | 1 | 5 | 19 |
| **Add chemistry to ParticleGAN tissue** | **1** | **3** | **18** |

Adding ParticleGAN moved resveratrol up two places. Four of five choices stayed the same. Depending on the missing measurements, our five could have **two fewer to four more** hits than chemistry alone and **zero to one more** than using the measured tissue combination. These ranges count shared unknowns only once. Even if every missing result broke our way we could not meet the planned two-hit gain against both. Training on a quarter, half or all of the available chemical families produced zero confirmed hits throughout. Restricting the list to reported results gave four unknowns and one miss among the first five.

* **Luteolin and GNE-3511** were the only two to pass in both cultures at 50 µM. Both missed without microglia at 25 µM. The 50 µM results came from a secondary comparison. Luteolin also missed the separate tau test. After an [artichoke extract in 14 people](https://pubmed.ncbi.nlm.nih.gov/15693705/), the higher peak total plasma level was [0.546 µM](https://pmc.ncbi.nlm.nih.gov/articles/PMC5421117/), largely conjugated. [Another preparation](https://pubmed.ncbi.nlm.nih.gov/9827549/) did yield free luteolin. Neither establishes 50 µM of free drug in brain. [GNE-3511](https://pubmed.ncbi.nlm.nih.gov/25341110/) is a research compound. We lack relevant human exposure and tolerability data for it.
* **Resveratrol** prevented 57%, 49% and 54% of the loss in the branch, connection and axon markers with microglia. Neuron count was missing. At 3.13 and 0.78 µM the connection figures fell to 27% and 24%, below our cutoff. At 50 µM it passed in the same culture. We found no paired reading at any concentration.
* Across the 102 unique molecules we also linked [35 to the tau screen and 32 to the amyloid screen](synapse/other_tests.csv). Lovastatin was the only first tau pass in that overlap. It failed the amyloid screen because cell survival was 73.5% against our 90% requirement. None of the 32 passed both amyloid and survival. These are training sources for the chemistry comparisons and provide context only.

## Why the concentration matters

The [119-person safety trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/) found less loss of daily function in a secondary comparison over a year, 6.3 points versus 9.2 on placebo. Cognitive measures showed no clear advantage. Participants on resveratrol lost weight and had greater brain volume loss of uncertain significance. A [smaller trial](https://pmc.ncbi.nlm.nih.gov/articles/PMC8571425/) with a different regimen was inconclusive. See the [human evidence and limitations](EVERYDAY.md).

The [week 52 table](https://pmc-oa-opendata.s3.amazonaws.com/PMC4626244.1/supp_WNL.0000000000002035_Tables.pdf#page=1) reports mean spinal fluid resveratrol of 0.45 ng/mL with a standard error of 0.14. Dividing by 228.247 gives **0.00197 µM**. Our model used 1 µM, roughly 507 times that mean. The 12.5 µM culture condition was about 6,340 times as high. Mean plasma was 13 ng/mL, with a separate subgroup peak of 85 ng/mL. None of these measurements tells us the free concentration at a synapse.

The corresponding spinal fluid means for the 3- and 4′-glucuronides and sulfate were 8.3, 11.2 and 12.6 ng/mL. Do not add these to the parent. In a [different study, Figure 4A](https://pmc.ncbi.nlm.nih.gov/articles/PMC11087200/), a 3-glucuronide gave a low-concentration viability signal after serum withdrawal in [rat cells](https://www.cellosaurus.org/CVCL_JY59). That gives a reason to distinguish the molecules. It cannot establish protection against Alzheimer’s disease or justify supplements.

## A second test where seven did pass

[Greenberg and colleagues](https://doi.org/10.1038/s41467-026-76837-1) studied **Sanfilippo syndrome type A**, a different disease. We scored neuron counts, astrocyte counts and electrical impedance at day 30. Impedance reflects properties such as coverage and cell shape. It does not measure firing. Each measure had to move at least a quarter toward the healthy control and improve in both halves of the wells.

Seven of 52 passed, 39 missed and six lacked complete data. Our five picks were quercetin, fingolimod, sirolimus, cannabidiol and resveratrol. **All five missed**, as did the five from chemistry alone and the five from the measured tissue combination. Resveratrol at 5 µM passed on averages but moved the wrong way in one half. Removing two borderline structure assignments did not change the zero. Carbamazepine was unclear at 5 µM and missed at 100 µM.

| Passed | Rank with combined model | Tested µM | Held up across control plates |
| --- | ---: | ---: | --- |
| Theophylline | 6 | 3 | Yes |
| Telmisartan | 14 | 5 | No |
| Huperzine A | 17 | 5 | No |
| Lumiracoxib | 35 | 100 | Yes |
| Probenecid | 36 | 500 | Yes |
| Acetyl-D-leucine | 43 | 1,000 | Yes |
| Allopurinol | 50 | 2,200 | Yes |

CellGemma alone with either tissue put theophylline second. Chemistry ranked it 22nd. Combining the scores pushed it out of our five. A later check in the same study gave limited support on synapses. See the [separate plate, exposure and safety review](../../../paper_watch/drug_screen/injury_screen/README.md). Nothing here establishes benefit in people.

## How to check our work

We knew some published outcomes. This retrospective comparison used the [plan](SYNAPSE_PLAN.md), [identity rules](SYNAPSE_IDENTITIES.md) and [rankings saved before grading](https://github.com/difflabai/alz-perturb-gan/commit/1fc2b2e78254726c011d552efd4acbff9ae1ad5b). We kept [all identities and exclusions](synapse/links.csv) and ranked distinct structures without requiring approval. Only two were common to both screens.

The three equal votes used a network trained on tau and cell energy, five chemical neighbors scored on amyloid and survival, and [CellGemma’s two-gene prediction](SECOND_GENE.md) with ParticleGAN tissue. We excluded every target chemical family from both training sets, retaining [1,132 and 864 molecules](synapse/training.csv). We cannot check CellGemma’s entire pretraining set. The archived 0.19.0 tissue predictions [reproduced on ParticleGAN 0.19.1](RELEASE.md). We repeated the new predictions and matched all five existing clinical predictions. A model’s ranking at a common 1 µM is a comparison tool. It cannot substitute for measured drug levels.

[Selections](synapse/orders.csv.gz) · [Measurements](synapse/structure.csv.gz) · [By concentration](synapse/doses.csv.gz) · [Other screen](synapse/injury.csv.gz) · [All methods](synapse/summary.csv.gz) · [5,000 family resamples](synapse/differences.csv.gz) · [Decisions](synapse/decision.csv.gz). Both primary comparisons to the combined model had zero observed extra hits. The resampling intervals on observed extra hits were zero to zero because neither list contained a confirmed hit. They cannot resolve missing measurements.

Run from this folder with the [active environment](../requirements.txt) and `PYTHONPATH=..:../trial_effects`. Use the project roots and local model snapshot in [the two-position study](SECOND_GENE.md).

```sh
for part in panel infer chem rank eval other
do
  python synapse_$part.py --check || exit 1
done
python -m unittest test_synapse
```

To replay the GPU work use `python synapse_infer.py "$GEMMA" --check`. To verify extraction from the original files use `python synapse_read.py --pdf "$BASSIL_SUPPLEMENT" --sheets "$GREENBERG_DIRECTORY"` with pdfplumber 0.11.7 and openpyxl. The archived tables suffice for the checks above.
