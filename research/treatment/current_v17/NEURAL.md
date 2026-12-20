# Did we miss a warning when we dropped thin samples?

**Yes. Our quality filter would have set aside 14 of the 16 drugs with fewer viable cells.** We should keep low-count samples on a separate warning list, even when we cannot use them to estimate a change in gene activity.

**No drug cleared the treatment checks.** Six compounds gave the desired RNA direction at two levels on every retained reading. The changes were small, all six came from one plate and none has evidence here of a benefit at a tolerable active level in the brain.

![On 77 compounds the model caught one warning in ten choices. Using the early RNA count at the same level caught nine.](../../../docs/neural-warnings.svg)

## What happened to the missing results?

We checked [raw RNA counts](neural_warning/rna.csv) from a mixed human neural cell line after 24 hours against [microscopy after 48 hours](neural_warning/microscopy.csv). The lab used 10 µM for the microscope check. Losing viable cells is a warning. It cannot tell us why the count fell or what a person would experience.

Of 80 drugs, **21** had fewer than three usable samples at 10 µM. We had 20 with enough samples before the 30,000-count filter and one with only two to start with. **14 of those 21** had a microscope warning. Of the **59** that stayed in the RNA comparison, just **two** had a warning. Those were torin2 and MG-132.

| Early check on all 80 | Warnings found out of 16 | Warnings missed | False alarms out of 64 |
|---|---:|---:|---:|
| Fewer than three retained samples at 10 µM | 14 | 2 | 7 |
| Below half the vehicle RNA count at 10 µM | 15 | 1 | 18 |
| Below half the vehicle RNA count at 1 µM | 5 | 11 | 2 |

We compared medians within each plate, including low-count wells. The half-count rule at 10 µM found 5 of 6 warnings on the first plate and 10 of 10 on the second. On the five compounds measured on both plates, microscopy agreed all five times. Switching to the second measurement left 15 of 16 warnings and 17 false alarms. [All checks and both plate choices](neural_warning/counts.csv).

The original investigators reported a link between RNA yield and viable cell count. We measured how many warnings our own filter hid and compared a way to recover them with our drug rankings. RNA yield also depends on preparation and sequencing. A warning deserves a separate measurement. A high count cannot establish safety.

## Did the models see the warnings in advance?

**No.** We could match structures for 77 compounds in 68 chemical families. There were 16 microscopy warnings. We reserved each whole family when predicting its results. We recorded [the comparison](https://github.com/difflabai/alz-perturb-gan/commit/6dc67499), [the inputs](https://github.com/difflabai/alz-perturb-gan/commit/e20b2f99) and [the forecasts](https://github.com/difflabai/alz-perturb-gan/commit/0d90a702) before scoring. The results were public and we had seen aggregate counts and some individual results. This is a retrospective comparison.

| Rule on the same 77 | Warnings in 5 | In 10 | Average precision |
|---|---:|---:|---:|
| ParticleGAN with CellGemma | 0 | 1 | 0.154 |
| Direct average with CellGemma | 0 | 1 | 0.156 |
| Average in eight dimensions with CellGemma | 1 | 1 | 0.158 |
| CellGemma before the cell description | 0 | 1 | 0.170 |
| Chemistry | 0 | 0 | 0.186 |
| Three chemical neighbors | 1 | 2 | 0.218 |
| After measuring RNA at 1 µM | 3 | 6 | 0.552 |
| After measuring RNA at 10 µM | 4 | 9 | 0.805 |

The last two rules have an advantage. They use early measurements on the actual cells. The first four combine chemistry with [CellGemma E4B](CONTEXT.md). We ran 624 inputs including blanks, with 620 distinct prompts. ParticleGAN used the [older brain model](SEATTLE.md) on release 0.19.0, Unified v21. Each rule had the same five slots and no unresolved outcomes. ParticleGAN picked exactly the same five as the direct average. It shared three with chemistry and none with either RNA count rule.

Average precision rewards finding warnings early over the whole list. With a quarter, half and all eligible families to learn from, ParticleGAN gave 0.176, 0.179 and 0.154. On the full comparison its difference from three neighbors was −0.064 (95% interval −0.188 to −0.007 across 10,000 matched family draws). Changing plates for the repeated compounds left its results unchanged. [All 21 rules](neural_warning/scores.csv) · [Individual choices](neural_warning/choices.csv) · [Paired differences](neural_warning/intervals.csv) · [Decision checks](neural_warning/comparisons.csv)

## What about the six RNA signals?

Using the same [older brain difference as the treatment check](TREATED.md), we could compare 1 and 10 µM on the same plate **63 times across 60 drug labels**. We required at least three retained wells per level and six untreated vehicle wells. The success rule was a positive score in every well at both amounts. Zero means no alignment. Even very small positive numbers pass this exploratory rule.

| Compound | Weakest score at 1 µM | At 10 µM | RNA count at 10 µM vs vehicle | Microscope warning |
|---|---:|---:|---:|---|
| Enzastaurin | +0.0127 | +0.0149 | 152% | No |
| Dactolisib | +0.0112 | +0.0059 | 37% | No |
| LY2090314 | +0.0057 | +0.0304 | 141% | No |
| Neratinib label | +0.0023 | +0.0138 | 110% | No |
| BIX 02565 | +0.0018 | +0.0020 | 95% | No |
| Y-27632 label | +0.0010 | +0.0089 | 100% | No |

The small panel of 950 genes gave three signals. Using 16,233 genes gave the six above, all on the second plate. They remained positive when the two doses had separate control wells, with one additional signal. The direct average gave seven with shared controls and the compressed average gave five. **Only dactolisib, enzastaurin, neratinib and Y-27632 were positive under all three profiles and both control rules.** A microscope warning was absent for all six. Dactolisib still triggered the RNA count check.

**How often would a signal occur without a drug?** For 58 comparisons there were enough control wells to mimic both groups and keep three or more controls. We reassigned these wells 10,000 times per group size and plate. Six observed comparisons passed. The simulation suggested **4.39** passes with vehicle alone. This is a noise check. It uses fewer remaining controls than the drug comparisons and repeats the same wells. It cannot estimate the chance that a particular signal is real. [Full comparisons](treated/neural_doses.csv) · [Simulation by plate](treated/neural_vehicle.csv) · [Results by rule](treated/neural_summary.csv) · [Microscopy links](neural_warning/repeats.csv)

## Could someone reach these levels?

**We could not verify the needed active exposure in human brain for any of the six.** We checked the material used, evidence in people and actual measurements separately. The [identity review](neural_warning/identities.csv) keeps every ChEMBL record sharing the same molecular connections. A missing stage does not establish that a compound has never been used in people.

- **Enzastaurin** had the largest minimum score over the two levels. The reagent and [ChEMBL parent](https://www.ebi.ac.uk/chembl/explore/compound/CHEMBL300138) match. A [glioma study](https://pmc.ncbi.nlm.nih.gov/articles/PMC2940576/) used an estimate of 95% plasma protein binding. Total plasma measurements including metabolites cannot validate free parent drug exposure in neurons.
- **Dactolisib** has an exact parent match. The 800 mg cohort in a [cancer combination study](https://pmc.ncbi.nlm.nih.gov/articles/PMC5447332/) had a reported mean plasma peak of 243 ng/mL, about 0.52 µM. Both nominal lab levels exceed this mean. That study cannot establish a ceiling or a brain concentration.
- **LY2090314** also matches exactly. The [human pharmacokinetic study](https://pubmed.ncbi.nlm.nih.gov/23305709/) describes rapid clearance. We did not verify sustained free brain levels corresponding to this 24-hour exposure.
- **Neratinib** lacks the specified double-bond geometry in the reagent registry. Even if it were the [clinical form](https://pubchem.ncbi.nlm.nih.gov/compound/9915743), [three surgical samples](https://pmc.ncbi.nlm.nih.gov/articles/PMC7035200/) had less than 1.50 ng/mL in cerebrospinal fluid. That limit is about 0.0027 µM. The lower test level was over 370 times that limit. This small study in people with brain metastases cannot define brain exposure in Alzheimer’s.
- **BIX 02565** matched a chemical record. The [cardiac study](https://pubmed.ncbi.nlm.nih.gov/26130615/) concerns cells and mouse hearts. It does not establish human brain exposure.
- **Y-27632** has unspecified stereochemistry in the screen registry. The named ChEMBL parent differs. [Use with transplanted cells in the eye](https://pubmed.ncbi.nlm.nih.gov/40032264/) cannot supply a brain concentration.

[Blood and fluid calculations](neural_warning/exposures.csv) divide ng/mL by parent molecular weight to obtain µM. The [eight earlier medicines](../neural/README.md) had no unanimous signals. The separate metformin and pazopanib pairs in the original blood comparison missed as well. Metformin has unresolved identity here. The later binding check also puts the pazopanib pair above the revised free estimate.

The next useful evidence would be a repeat at a verified free concentration with neurites and activity preserved in cells from different people. The outcome that matters is memory and independence with tolerable harms.

## Reproduce the comparison

[Rodriguez and colleagues](https://doi.org/10.1038/s41467-021-21330-0) provided the [RNA data](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164788) and [Supplementary Data 3](https://pmc-oa-opendata.s3.amazonaws.com/PMC7884393.1/41467_2021_21330_MOESM4_ESM.xlsx). We matched the IsToxic labels by reagent, plate and name. We transformed counts and added scores, flags and chemical links. Study supplement data are adapted under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Chemical records from [ChEMBL 37, EMBL-EBI](https://www.ebi.ac.uk/chembl/) are adapted under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). That license applies to the adapted registry data.

Use the [neural study files](../neural/REPLAY.md) as `REN`, the [gene dictionary](../tissue_check/REPLAY.md) as `HGNC`, the [ChEMBL database](../active_forms/REPLAY.md) as `CHEMBL` and the [context environment](CONTEXT.md). Set `LUNG` to the root of the [COPD checkout](https://github.com/difflabai/copd-perturb-gan/tree/cf3b44d1671dc3c1e87214cfc16bb8ea9eaa7e5a). The first three commands use tracked files. The model check uses the pinned snapshot. Add `--cache "$EMPTY_DIR"` to the model check to repeat GPU inference with an empty cache.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset MKL_CBWR
python -B -m unittest test_neural_counts
python -B neural_identity.py --check
python -B neural_chart.py --check
python -B treated_levels.py "$REN/counts.gz" "$HGNC" --check
python -B neural_context.py "$REN/hms.sdf" "$GEMMA" --check
python -B neural_rank.py "$REN/source4.xlsx" --check
python -B neural_score.py "$REN/source4.xlsx" --check
python -B neural_identity.py "$CHEMBL" --check
```
