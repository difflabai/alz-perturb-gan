# Which compound cleared both Alzheimer’s cell tests?

**One out of 1,056 cleared both early tests. It missed the follow-up.** Dichlorophene lowered two Alzheimer’s markers in separate experiments. When the lab checked again, the amyloid result held but the tau and cell energy result did not. **We would set it aside.** We found no evidence here of better memory or everyday function.

![Of 1,056 compounds, 105 passed two amyloid marker checks, 17 also passed the cell check and one also passed the early tau and energy test. That one missed the follow-up. In 20 choices, chemical similarity found three of the 17 and ParticleGAN none.](../../../docs/amyloid-check.svg)

## Why the last test changed our answer

In [one neuron experiment](https://pubmed.ncbi.nlm.nih.gov/29166618/), dichlorophene at 2 µM produced 25% less Aβ42 than the control. The ratio to Aβ40 also fell and the cell count was 106% of control. At 1 µM Aβ42 was still 21% lower. That second test used another clone from the same person and lacked a survival reading.

In [the other neuron experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC6414424/), both early measurements at 5 µM showed a lower share of phosphorylated tau while retaining the ATP signal we used to check cell energy. On [two later readings](../../../paper_watch/drug_screen/RETEST.md), one failed the tau check and the other failed the ATP check.

| Later test on dichlorophene | Tau score, needed below −2 | Energy score, needed at least −1 |
|---|---:|---:|
| First | **+.47, missed** | −.46 |
| Second | −2.33 | **−1.37, missed** |

These are standardized scores within a lab. A higher cell count at one time cannot tell us whether nerve cells still communicate. We have no measurement of tolerable active brain exposure for this compound. It would take an independent result preserving neuronal structure and electrical activity at a plausible free concentration to reconsider it.

## Did our models find the right compounds?

We chose five per group in four held-out groups of chemical families. Every method had 20 choices from the same 1,056 compounds. To pass, a compound needed **at least 20% less Aβ42, no increase in the Aβ42 to Aβ40 ratio and at least 90% of the control cell count** at 2 µM. We scored the first two tests even when cell numbers were low so the reader can see the cost of skipping the third.

| How we picked 20 | Passed both amyloid markers | Also passed cell count | Repeated markers at 1 µM | Low cell count among all 20 |
|---|---:|---:|---:|---:|
| Five most similar chemicals | 5 | **3** | 1, one unresolved | 11 |
| Measured tau and energy | 8 | **2** | 2 | 11 |
| Earlier neural network | 5 | **1** | 1 | 13 |
| ParticleGAN with all inputs | 5 | **0** | 0 | 15 |
| Same search without CellGemma | 8 | **0** | 0 | 15 |
| Same search without measured tau and energy | 1 | **0** | 0 | 13 |
| Same search without the generated cell profile | 4 | **1** | 1 | 14 |

The expected number from 20 random choices was 0.32. The similarity rule found betamipron, nialamide and iproniazid sulfate. Only betamipron repeated, nialamide missed and iproniazid sulfate had no matched retest. All three came from just **two families**. Removing the biggest family without replacing any choices left one hit. We would keep chemical similarity as a comparison in another experiment. The full model missed the [decision rule](AMYLOID_PLAN.md).

**Using the lab measurements found two repeat signals.** Ranking by the smaller margin of the measured tau and ATP scores found dichlorophene and primaquine. Primaquine narrowly missed the early tau threshold. It also had a [separate toxicity warning in neurons and an exposure gap](../../../paper_watch/drug_screen/amyloid/README.md#two-examples-that-change-a-decision). The two repeat signals are reasons to keep the extra checks. Neither is a treatment recommendation.

### What held up on a second look?

* **Across the full set**, 88 of 105 compounds that met both amyloid marker thresholds failed the cell-count check. Of the 17 remaining, 12 passed the lower-amount marker check, one missed and four were unresolved. We required at least 10% less Aβ42 and no ratio increase at 1 µM. The follow-ups were selected, so this cannot estimate a general repeat rate.
* **Eleven compounds** passed both initial tau and energy readings. Seven had later data, five still passed. Five of the original 11 met both amyloid marker thresholds. Only dichlorophene also met the cell count threshold. Restricting the analysis to 1,009 single, unchanged and exactly matched structures gave the same overlap. [See all 27 that passed either initial screen](amyloid_cross/followup.csv).
* **Training size mattered.** At a quarter of the training families, ParticleGAN found two hits, bromopride and tioxolone. At half and full training it found zero. With full training one seed found a hit, the other found none. The combined score correctly ordered 44.5% of the 2,629 eligible pairs. The measured tau and energy scores reached 62.8%. Choosing the smaller fit after seeing this would overstate what we learned.
* **There were few independent positives.** Four groups each held 264 compounds. One contained a single family of 256. There were 447 families in total. The full model found three fewer hits than the similarity rule. The central 95% interval on this difference was −8 to 0 when resampling chemical families together, keeping lists fixed. There is just one donor behind the primary amyloid screen.

## How to check the result

This is a retrospective methods test using known public data. Earlier [amyloid comparisons](../../../paper_watch/drug_screen/amyloid/README.md) and [identity corrections](../../../paper_watch/drug_screen/amyloid_model/IDENTITIES.md) informed the plan. We [specified the new analysis](https://github.com/difflabai/alz-perturb-gan/commit/4e954be881aa0b949d285a4bc5708217157b7901), trained on separate families, [saved all 43 lists](https://github.com/difflabai/alz-perturb-gan/commit/bb8fa2ad69395311125973b929c6e1c5bb679122) and [scored the lists](https://github.com/difflabai/alz-perturb-gan/commit/60767ee1c307b1e28d11207b3fd2e99065ea9a7a). We added the later tau cross-check after seeing the overlap.

We joined full chemical keys, kept the least favorable primary reading per parent and required the original exact intervention link for a retest. The two screens differ in formulation, concentration and donor. A parent match cannot establish that the same amount of active drug reached the cells. [All 1,056 outcomes](amyloid_cross/outcomes.csv) · [Choices and measurements](amyloid_cross/all_picks.csv.gz) · [Scoring and uncertainty](amyloid_cross/summary.csv) · [List overlap](amyloid_cross/overlap.csv.gz) · [Frozen round](../../rounds/2026-12-20-amyloid/)

The search combines chemistry, RNA, cell images and counts, measured tau and ATP, and [CellGemma scores on four cell profiles](CONTEXT.md). ParticleGAN proposes weights after seeing the best 24 starting rules in the training groups. Its generated cell profile is also one of the four inputs. We retrained with each group of inputs removed. The [earlier network](../../../paper_watch/drug_screen/README.md) supplied archived predictions on tau and energy. Its original folds differ. Use [the warning study environment](WARNINGS.md) with [ParticleGAN 0.19.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.19.0) and Unified v21. Run here with the common COPD repository set in `LUNG`.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONPATH=..:../trial_effects
python -B amyloid_data.py --check
python -B amyloid_fit.py --check
python -B amyloid_eval.py --check
python -B amyloid_later.py --check
python -B amyloid_chart.py --check
python -B -m unittest test_amyloid_cross
python -B ../../score.py ../../rounds/2026-12-20-amyloid/picks.json ../../rounds/2026-12-20-amyloid/outcomes.csv
```

The model check replays both saved runs for every training group, size and input set. Add `--refit` to train again. The tautomer search met RDKit’s enumeration limits on some structures. Our family checks reduce but cannot eliminate every possible relationship.
