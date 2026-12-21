# Did a reverse drug search improve the shortlist?

**Adding reverse search cost us a lab signal.** Suloctidil fell from second to 340th out of 750. The first five missed every tau signal. In the separate test of daily activities, the new list found the same result with galantamine as the simpler searches.

![Only seven of 13 tau signals could be ranked. The first was second with the forward model and chemistry but 249th with both directions.](../../../docs/inverse.svg)

## Which results changed?

**Suloctidil** ranked second with chemistry alone and with the forward model. It passed the lab test. DrugReflector put it 700th. Combining the ranks dropped it to 340th. Its worst tau reading was −2.87, with ATP only 0.035 above the limit. A [stroke trial](https://pubmed.ncbi.nlm.nih.gov/2988158/) reported four suspected cases of clinical hepatitis attributed to suloctidil. Its value here is as a check on the ranking. We have no evidence from this screen that it would preserve memory with tolerable harms.

Our first five were **thiabendazole, zaprinast, fluconazole, sulindac and chloroquine diphosphate**. None met both tau and cell-energy checks. Fluconazole and chloroquine diphosphate had low ATP warnings. The first pass was benzoxiquine in 249th. Three chemical neighbors found atorvastatin fourth. [The original study comparison](CONTEXT.md) showed why the first real tau measurement was a strong alternative.

**Six of 13 lab signals had no match.** Two had catalogue entries without a model output, three matched only in connectivity, and one was absent or unresolved. We kept different stereochemistry separate. Of the seven we could rank, lovastatin, simvastatin and atorvastatin all had a screen concentration above the recorded unbound blood estimate. We lack a supported brain exposure and a functional benefit.

**The daily activity result was already visible.** Only 14 of the 39 trial drugs matched. Galantamine was the single positive result among them, with seven unclear. It ranked third in the combined list and first in the forward list. Trial size also found it. Among the other three choices, memantine missed this particular comparison and levetiracetam and melatonin were unclear. See the [chosen studies and harm checks](EVERYDAY.md).

## How did the three networks work together?

[ParticleGAN 0.19.0](LABELS.md) learned the tissue patterns. We used those twice. The [forward search](CONTEXT.md) combines chemical structure with Google’s [CellGemma](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) estimates for each drug. It learns to predict the lab outcome from other chemical families. The new [reverse search](https://github.com/Cellarity/drugreflector/tree/27119b7ac963b142b59894c835223c726afc5fa4) takes an RNA change and asks which drugs might produce it. We averaged the two ranks, giving them equal weight. We asked for movement away from the pattern seen in the disease.

**Only 750 of 1,516 drugs had an exact parent match to a model answer.** DrugReflector has no concentration input here. Its scores rank possible matches to an RNA direction, without indicating how much drug is needed. We kept the same matched pool for every rule.

| Rule | Lab passes in five | Unclear | Cell warnings | First pass | RNA passes in ten |
| --- | ---: | ---: | ---: | ---: | ---: |
| Combined | 0 | 0 | 2 | 249 | 2 |
| Forward | 1 | 0 | 0 | 2 | 4 |
| Reverse | 0 | 0 | 0 | 95 | 3 |
| Chemistry | 1 | 0 | 1 | 2 | 4 |
| Three neighbors | 1 | 0 | 2 | 4 | 4 |
| Combined with measured tissue | 0 | 0 | 2 | 218 | 2 |
| Combined with compressed tissue | 0 | 0 | 1 | 241 | 3 |
| Blank | 0 | 0 | 1 | 83 | 4 |
| Opposite | 0 | 0 | 0 | 102 | 1 |

The last column asks a separate question about measured RNA in 40 matched neural drugs. Five slots per block. The two screens have different drug panels and different endpoints. Blank uses a zero RNA vector. Opposite asks for the reverse of the requested change.

With a quarter, half and all available training families, the combined list found 0, 0, 0 passes in five. The first signal ranked 221, 78, 249, respectively. Expanding to ten choices at full training gave 0 confirmed and 0 unclear. No method change earned a new test by the [predeclared rule](INVERSE_PLAN.md). The earlier results were known. These are retrospective comparisons.

## Where does the model lose the drug information?

Give the model two unlabeled responses and two drug names. Does it assign them correctly? We used the same 806 pairs from different chemical families at the same concentration in the same block. Guessing averages 50%. Matching a drug does not imply a useful treatment effect.

| Source of the RNA change | Correct matches | 95% interval |
| --- | ---: | ---: |
| DrugReflector on measured changes | 85.2% | 77.6% to 91.5% |
| CellGemma on generated tissue alone | 71.1% | 57.5% to 82.2% |
| Generated tissue and assay controls | 59.2% | 46.6% to 70.7% |
| Measured tissue and assay controls | 59.2% | 46.7% to 70.4% |
| Compressed tissue and assay controls | 60.7% | 48.0% to 72.3% |
| Calibrated RNA predictions | 63.7% | 53.7% to 73.4% |
| Original forward comparison | 64.0% | 53.8% to 74.0% |
| Lab repeats | 86.0% | 78.6% to 92.0% |

The reverse model could identify 85.2% of pairs from measured RNA and 71.1% from CellGemma using generated tissue alone. Adding controls brought this to 59.2%. The comparison of tissue alone with the calibrated forward method is inconclusive. Our RNA passes were rucaparib and vandetanib, both [sensitive to the plate and control choices](CALIBRATION.md).

Rows one to six use DrugReflector to assign names. The last two use the direct [RNA comparison](CALIBRATION.md) on exactly these pairs. Intervals keep predictions fixed, reweight whole chemical families 10,000 times and account for both members of each pair. They cannot capture new donors or changed laboratory methods.

**Pipeline check.** DrugReflector correctly matched 98.6% of different-family pairs across 748 LINCS profiles, falling to 6.0% after sign reversal. These profiles may overlap its training data. We use this only to check the direction and identifier mapping. The tissue query covered 938 of 978 input genes, the assay covered 936 and the LINCS table covered 976. Missing inputs were filled with zero. The blank control cannot be scaled to unit variance.

## What about other existing drugs?

In a separate [library](../repurpose/PROTOCOL.md), the first five by the reverse score alone were **rucaparib, ubenimex, veliparib, cilostazol, moxifloxacin**. The direct and compressed patterns put the same drug first. All five missed the earlier target RNA check. Rucaparib passed the separate neural RNA test on average, then missed when we split the controls. See the [complete ranking with exposure and listing checks](inverse/review.csv). A previous listing, product match or approval in any country cannot establish current local availability or a benefit in this disease. A missing exposure limit is an open question.

## How to reproduce it

21 December 2026 · [Plan](https://github.com/difflabai/alz-perturb-gan/commit/0064559a6e92a08297f6a194afe810e92804544a) · [Frozen rankings](https://github.com/difflabai/alz-perturb-gan/commit/65e3fa2e11fc991703a6c2a64f390125477c895b) · [Missing scores](inverse/coverage.csv) · [Selections and grades](inverse/graded.csv.gz) · [All comparisons](inverse/results.csv) · [Paired differences](inverse/paired.csv) · [RNA matching](inverse/recognition.csv) · [LINCS check](inverse/check.csv)

Use the [research environment](../requirements.txt) on CPU. Set LUNG, BONE and NEURON to the three project roots. Set LINCS to the [frozen public metadata](https://github.com/difflabai/copd-perturb-gan/blob/b9e6574a072ba5916f9ee1dea31da56c6ad2c517/research/treatment/lincs/REPLAY.md) directory. Use the [older neuron study](CONTEXT.md) SOURCE and CACHE. Use the [assay inputs](CALIBRATION.md) for the matching command.

Set DR to the local directory containing the three [research checkpoints](https://doi.org/10.5281/zenodo.17437512) under the [publisher’s terms](https://github.com/Cellarity/drugreflector/blob/27119b7ac963b142b59894c835223c726afc5fa4/LICENSE.txt). This is a noncommercial comparison with an independent CPU reader. It verifies all three file hashes. Against the publisher’s implementation the top answer matched on 16 of 16 numerical tests, including eight with 167 landmarks missing. The maximum absolute difference in any raw output was below 0.000013.

```sh
export PYTHONPATH=..:../trial_effects
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B inverse_rank.py "$DR" "$SOURCE" "$CACHE" --check
python -B inverse_match.py "$DR" "$COUNTS" "$HGNC" --check
python -B inverse_eval.py --check
python -B inverse_coverage.py "$DR" --check
python -B -m unittest test_inverse
```
