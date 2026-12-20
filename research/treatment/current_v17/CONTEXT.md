# Did the older brain samples help us choose a neuron test?

**No. The first signal ranked 460th of 1,086.** Our new model missed all seven signals in its first ten choices. Chemistry found one. Using a first lab reading to choose five retests found three. We would keep the lab reading.

![The first ten choices missed all seven signals. Chemistry found one, and the first lab test found five in ten.](../../../docs/cell-context.svg)

The [original study](../wider_tests/README.md) measured the ratio of phosphorylated tau to total tau and a cell energy marker, ATP. We required a low ratio and preserved ATP at 5 µM on both readings. A fall in ATP was a separate warning. A laboratory response cannot show that someone kept their memory or independence.

**Our first five** were (S)-(+)-camptothecin, thiabendazole, benoxinate hydrochloride, topotecan hydrochloride and tetracaine hydrochloride. [Check individual results, identity and exposure](context/choices.csv).

**A better fit to brain samples did not mean better drug choices.** Topotecan, our fourth pick, triggered the ATP warning. The [three that repeated after a good first reading](../wider_tests/README.md) were berberine, lovastatin and atorvastatin. A separate neuron screen flagged damage with berberine. Both statins were tested far above our estimates of free levels in blood.

Lovastatin illustrates the remaining gap. Its lab amount was about 4,000 times our [estimated free peak in blood](../cell_checks/README.md). We would need evidence at a plausible active level in the brain with neuronal structure and function preserved before considering a treatment study.

## Could we have picked better tests?

We ranked **1,086 compounds from 484 chemical families** that also had drug RNA data near the test level. Of these, 7 met the target, 0 were unresolved and 133 had a separate warning. The first lab test is a higher-cost comparison. It uses one of the two readings required for success. These results were already public. We recorded [the rule](https://github.com/difflabai/alz-perturb-gan/blob/e7447cedb3d7605d64545cc3cb3eb9c64f85c2ec/research/treatment/current_v17/CONTEXT_PLAN.md) and then [the predictions](https://github.com/difflabai/alz-perturb-gan/tree/e2cd494ed1b35ee7148a7c2aa2fa145db2ec1e62/research/treatment/current_v17/context) before scoring this new run.

| Ranking | Target in 5 | Unknown in 5 | Warnings in 5 | Target in 10 | Average precision |
|---|---:|---:|---:|---:|---:|
| ParticleGAN → CellGemma | 0 | 0 | 1 | 0 | 0.0050 |
| Direct average → CellGemma | 0 | 0 | 2 | 0 | 0.0047 |
| Average in eight dimensions → CellGemma | 0 | 0 | 1 | 0 | 0.0050 |
| Earlier ParticleGAN combination | 0 | 0 | 1 | 0 | 0.0054 |
| Earlier measured combination | 0 | 0 | 1 | 0 | 0.0055 |
| Chemistry | 1 | 0 | 2 | 1 | 0.0603 |
| Three similar compounds | 0 | 0 | 2 | 1 | 0.0318 |
| First lab test alone | 3 | 0 | 0 | 5 | 0.6669 |

Average precision gives more credit to targets found early in the whole list, omitting unknown outcomes. Our model and the simpler eight-dimensional average shared **4 of five picks**. The direct average shared 3. The improvement in average precision over the simpler eight-dimensional average was 0.0001 (95% interval -0.0005 to 0.0009). 9,984 of 10,000 paired resamples of chemical families could be scored. Predictions stayed fixed. [The rule to justify another test](context/decision.csv) did not pass.

- **More training data.** At a quarter, half and all available families, average precision was 0.0047, 0.0061, 0.0050. Full training started with 1516 compounds in 618 families. Each prediction excluded its own family, leaving at least 1171 compounds. This holds out chemical families within the same study. It cannot establish performance in a new laboratory.
- **Stricter identity checks.** 0 targets and 0 unknown in five from 1085 compounds.
- **Drop the RNA requirement.** The new CellGemma and chemistry ranking alone found 0 targets and 0 unknown in five from 1516 compounds. There were 13 targets and 0 unresolved in that larger set.

[All 26 comparisons and training sizes](context/results.csv) · [Paired differences](context/intervals.csv) · [How far the rankings moved](context/changes.csv)

## Did the new model actually change CellGemma's input?

We used [the model that improved the fit in older people](SEATTLE.md). Its training groups used brain donors aged 80 and up, giving men and women equal weight. No Seattle samples entered the drug comparison. We kept the original tissue score fixed. We changed the profile CellGemma saw while leaving each drug and amount alone.

We used [ParticleGAN 0.19.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.19.0) with Unified v21, both labels in each update, three training folds and two seeds. We took the difference between the two groups after 3,000 updates. We also computed the difference without ParticleGAN, both directly and after compressing cells to the same eight coordinates. Each difference was added to a shared reference. The same conversion turned each profile into a ranked gene list for Google CellGemma.

- Of 1,000 genes, 999 were in both the generated list and the compressed average. 186 were in exactly the same position. The direct average shared 989 genes, 75 in the same position.
- We ran [6,068 inputs](context/inference.json) through CellGemma E4B, including blanks. The drug-only portion was unchanged in 1,517 of 1,517 comparisons across the four inputs. After subtracting the matching blanks and reference response, median cosine similarity to the generated features was 0.874 for the compressed average and 0.783 for the direct average.
- We gave chemistry and CellGemma equal weight when predicting each laboratory reading. For the primary ranking, we averaged the percentile rank of that prediction with the existing tissue rank. The extra check changing the tissue score used 940 matching genes. [What we specified](CONTEXT_PLAN.md) · [What changed](context/input_genes.csv)

## Reproduce the comparison

Use the [screen environment](../wider_tests/REPLAY.md) and [release setup](RELEASE.md). Run here with one CPU thread per numerical library. The saved outputs support the ranking and outcome checks without a GPU.

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
unset MKL_CBWR
python -B context_rank.py --check
python -B context_score.py --check
python -B context_chart.py --check
python -B -m unittest test_context
```

Set `DATA` to the folder containing `psychad-neurons.h5ad` and `CACHE` to the [shared projection directory](SEATTLE.md) created by `shared_data.py`. For the model check use the pinned [Google CellGemma snapshot](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) as `GEMMA`. The second command checks the prompts and saved features. For a fresh inference run append `--cache "$EMPTY_DIR"` with the recorded GPU environment and a fresh working directory for the cache.

```bash
python -B context_data.py "$DATA" "$CACHE" --check
python -B context_forward.py "$GEMMA" --check
```
