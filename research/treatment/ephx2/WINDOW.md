# What would establish central exposure to EC5026?

**Ask for paired human free concentrations and central sEH engagement.** Even the answer to a narrower question, whether free parent drug reaches one biochemical benchmark, changes across reasonable models. A [PET tracer for sEH](https://pubmed.ncbi.nlm.nih.gov/33585963/) has been studied in seven healthy adults. That study establishes imaging feasibility. It provides no occupancy measurement for EC5026.

## How much reaches the relevant compartment?

The highest [single-dose group](https://pmc.ncbi.nlm.nih.gov/articles/PMC11413051/) with six healthy participants had a geometric mean total peak of 742 nM. Dividing the geometric mean total AUC over 48 hours by 48 gives 315 nM. Applying a fixed 2.5% free fraction reported in [WO2025235691A1, paragraphs 0386–0389](https://patents.google.com/patent/WO2025235691A1/en) gives the plasma values below. This assumption comes from a patent. Binding could vary with the person, time and concentration. The same filing reports active metabolites, M3a and M3b. Their central contributions are unknown and excluded here.

The table gives the **unbound central to unbound plasma concentration ratio** that would be required for the parent to match each reference. These are break-even calculations. Peaks could occur at different times.

| Plasma summary | Estimated free plasma | To match 0.40 nM | To match 1.73 nM | To match 100 nM |
| --- | ---: | ---: | ---: | ---: |
| Peak | 18.56 nM | 0.022 | 0.093 | 5.39 |
| First 48 h average | 7.88 nM | 0.051 | 0.220 | 12.70 |

The first two are reported half-maximal inhibitory concentrations against human enzyme with [CMNPC](https://www.ebi.ac.uk/chembl/explore/assay/CHEMBL5036668) and [14,15-EET](https://www.ebi.ac.uk/chembl/explore/assay/CHEMBL5543748) as substrates. Neither defines the tissue concentration needed for benefit. The last column asks what it would take if our nominal CellGemma challenge had to be reached as free drug. Free concentrations in that hypothetical culture are unknown. [Source conversions](human.csv) · [Assays](binding.csv) · [All cohorts](window.csv)

## Does the model settle this?

| Reference applied to EC5026 | Ratio | Implied central peak | Implied 48 h mean |
| --- | ---: | ---: | ---: |
| Equal free concentrations | 1.000 | 18.56 nM | 7.88 nM |
| Animal training median | 0.420 | 7.80 nM | 3.31 nM |
| Three nearest training drugs | 0.066 | 1.23 nM | 0.52 nM |
| Kernel ridge | 0.227 | 4.22 nM | 1.79 nM |

The [earlier model](../brain_exposure/README.md) learned on 111 animal brain to plasma ratios. It came within a factor of three on 22 of 32 human spinal fluid to plasma ratios, missing its accuracy requirement. The nearest training fingerprint to EC5026 has Tanimoto similarity 0.224. None of the four structures in [this application](predicted_ratios.csv) overlapped training or clinical evaluation drugs by parent identity.

Applying the 29th of 32 sorted absolute log errors as a factor of 4.25 in each direction moves the 1.79 nM estimate to 0.42–7.60 nM. This is a sensitivity check across different compartments, with no coverage guarantee. The [mouse tissue regression](MOUSE.md) uses total concentrations. Substituting that slope for a human unbound ratio would mix quantities.

Keep the [learning-curve question](share.md) open. Ask whether paired human data for parent and metabolites show sustained central inhibition at tolerable exposures, and whether neuronal function changes. No result here supports a human regimen or establishes an effect on memory.

## Replay

Use the [two source files and environment for the exposure model](../brain_exposure/README.md#replay). From this directory run `python -B window.py /path/to/files` and `python -B -m unittest test_window`. The script verifies both tables and leaves the mouse regression intact.
