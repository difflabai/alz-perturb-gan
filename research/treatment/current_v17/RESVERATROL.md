# Can our model choose which form of resveratrol to study?

**No. At the level measured in spinal fluid, resveratrol ranked 14th of 52. Writing the same chemical structure a different way moved it to 42nd.** The model's slight preference for a form made by the body also reversed. We would keep the forms separate in any follow-up study.

![The original prediction ranked resveratrol second. At 1.97 nanomolar, rankings ranged from 14 to 42 as the wording changed.](../../../docs/resveratrol.svg)

## What did we change?

Our [longer answers](FULL_DECODER.md) put resveratrol first of 39 drugs with trial data on everyday function. Here we tested the earlier [two-position prediction](SECOND_GENE.md) against the 51 other molecules in a **separate neuron study**. Its original gene score ranked resveratrol second of 52. Adding chemical properties made it third. The chart uses the gene score alone and keeps those 51 comparison scores fixed. It asks how far one input moves. It cannot tell us where every drug would rank at its actual exposure.

We used Google's [CellGemma](https://huggingface.co/google/cellgemma-e4b/blob/6212145e0131d3744171739ea5232afc6aaa7c76/README.md) with the same Alzheimer’s neuron profiles verified on [ParticleGAN 0.19.1](RELEASE.md). In the [neuron study](SYNAPSE.md) resveratrol passed one check at a concentration roughly 6,300 times the average in spinal fluid. The second result is missing. Neither the lab result nor these predictions can establish that resveratrol preserves memory or everyday activities.

## Which forms actually reached spinal fluid?

The [52-week clinical study](https://pmc.ncbi.nlm.nih.gov/articles/PMC4626244/) measured the original drug and three forms the body makes from it. Spinal fluid concentrations give context for a model. They do not tell us the free concentration at a synapse. We used each form’s own mean, kept them separate and compared them again at a common 10 nM.

| Form | Spinal fluid, ng/mL | Converted mean ± SE in nM | Rank at its mean | Rank at 10 nM | Rank at 1,000 nM |
|---|---:|---:|---:|---:|---:|
| [Resveratrol](https://pubchem.ncbi.nlm.nih.gov/compound/445154) | 0.45 | 1.97 ± 0.61 | 14 | 15 | 2 |
| [3-O-glucuronide](https://pubchem.ncbi.nlm.nih.gov/compound/5273285) | 8.3 | 20.53 ± 3.21 | 14 | 8 | 12 |
| [4′-O-glucuronide](https://pubchem.ncbi.nlm.nih.gov/compound/5273284) | 11.2 | 27.70 ± 4.20 | 15 | 14 | 2 |
| [3-O-sulfate](https://pubchem.ncbi.nlm.nih.gov/compound/25113755) | 12.6 | 40.87 ± 5.19 | 23 | 22 | 27 |

Each row replaces resveratrol in the original panel. Two forms can occupy the same place even with slightly different scores. SE is the standard error of the measured mean. To convert ng/mL to nM we multiplied by 1,000 and divided by the molecular mass in g/mol. The [trial supplement, Table e-1](https://pmc-oa-opendata.s3.amazonaws.com/PMC4626244.1/supp_WNL.0000000000002035_Tables.pdf#page=1) lists the sulfate standard as a sodium salt. Using its mass instead gave 38.15 nM and rank 25. [Exposures](resveratrol/exposure.csv) · [All 58 non-conflicting inputs](resveratrol/panel_ranks.csv)

## Does the apparent preference survive small changes?

A [cell study, Figure 4A](https://pmc.ncbi.nlm.nih.gov/articles/PMC11087200/) found a viability signal for the 3-O-glucuronide and 3-O-sulfate at 10 nM under serum withdrawal in a [rat cell line](https://www.cellosaurus.org/CVCL_JY59). It did not establish that either was better than the parent or that they protect human neurons in Alzheimer’s. We left the 4′ form ungraded.

We compared the predicted change in gene activity with the disease pattern. A positive difference below means the model favored the metabolite over resveratrol. Scores have no clinical units. Only the text in one field changed at a time.

| Score difference | Usual input | Same generic name | Equivalent structure notation | Extra zeros in concentration |
|---|---:|---:|---:|---:|
| 3-O-glucuronide at each form’s spinal fluid mean | +0.00077 | **−0.00425** | **−0.01143** | +0.00440 |
| 3-O-glucuronide at 10 nM | +0.00517 | +0.00186 | +0.00369 | +0.00535 |
| 3-O-sulfate at 10 nM | −0.00846 | −0.01865 | **+0.03221** | −0.01107 |

* The 3-O-glucuronide led in **26 of 48** checks. The sulfate led in **15 of 24** at 10 nM. These are variations of the same model inputs, so the counts measure stability. Even at 10 nM, the glucuronide’s margin was smaller than the change caused by rewriting either molecule. Neither cleared our [rule](RESVERATROL_PLAN.md).
* We held the concentration and the name constant and switched from the canonical structure string to the equivalent PubChem string. We checked every complete chemical identifier, including stereochemistry. The primary score fell on all eight matched examples. The median loss was **31 rank positions**. The alternative notation also added two to eight model tokens. This comparison cannot separate a length effect from other changes in encoding.
* The [extra diagnostics](resveratrol/field_changes.csv) showed the same direction for all eight measured and all eight compressed examples. Subtracting the reference tissue response reversed all eight shifts with ParticleGAN. Both halves of the numerical approximation reproduced the switch for the 3-O-glucuronide at the spinal fluid means. This implicates the input and scoring method. Increasing the number of model seeds alone cannot resolve it.
* For the original drug, changing the average spinal fluid concentration by one standard error gave rank 15 in either direction. The [deliberately conflicting names](resveratrol/conflicts.csv) were kept out of the rankings. Switching the two names at 10 nM changed the two scores by less than 0.001 each. Using a common name was enough to change the preference at the spinal fluid means.

**Decision.** Keep the [human daily function question](EVERYDAY.md) separate. A repeat would need comparable exposure and formulation, a planned functional outcome, weight and serious harms. There is no basis here for recommending a supplement. Before choosing forms by model output, we’d want an independent comparison of neuron function and health at relevant levels that also rules out a ranking driven by the text input.

[Locked predictions](https://github.com/difflabai/alz-perturb-gan/commit/552545197b59c230a4a06d97f87d44163a04d6a3) · [Score margins](resveratrol/contrasts.csv) · [Decisions](resveratrol/decision.csv) · [Which position mattered](resveratrol/position_checks.csv) · [Size of each change](resveratrol/variation.csv)

## Replay

We generated 244 unique prompts (60 inputs plus a blank, in four tissue states). Each prediction ran twice. We required exact agreement between runs and with the earlier blank and original 1 µM parent. After scoring we added diagnostics on which input fields and predicted positions affected the ranks. These cannot alter the decision.

Run from this directory in the [current environment](RELEASE.md). The saved predictions allow a CPU replay.

```sh
export PYTHONPATH=..:../trial_effects
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B resveratrol_panel.py --check
python -B resveratrol_infer.py --check
python -B resveratrol_score.py --check
python -B resveratrol_variation.py --check
python -B -m unittest test_resveratrol
```

With the pinned local model snapshot in `GEMMA`, the supplement in `PDF` and the published 0.19.1 wheel in `W`, verify the inputs with `python -B resveratrol_panel.py --check --model "$GEMMA" --pdf "$PDF"`. Repeat inference with `python -B resveratrol_infer.py "$GEMMA" --wheel "$W" --check` on the [recorded setup](resveratrol/predictions.json).
