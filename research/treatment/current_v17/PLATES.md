# Could other drug levels reveal an Alzheimer’s lead?

**No drug passed the gene test at two plausible levels.** We could check 68 pairs of concentrations, but those pairs came from only 11 drugs. Trying other levels added no new drugs.

![Eleven drugs had two repeated concentrations. None passed the gene check even on average.](../../../docs/repeat-levels.svg)

## Which results deserve a closer look?

| Drug | What looked interesting | Why we stopped |
| --- | --- | --- |
| Lamotrigine | At 3.1 and 6.3 µM its average direct scores were positive. | Both averages (0.034 and 0.039) fell below 0.05. Some individual readings went the other way. |
| Topiramate | One of the model’s first ten choices was within its blood estimate. | It fell short on the repeat reading. |
| All 11 paired drugs | Seven had at least one pair supported by two sources of growth measurements. | None passed both gene averages on any pair. |

A positive score alone is too weak. We used the same minimum as in the earlier comparison. Even if every missing growth check were favorable, the two-level RNA result would still be zero.

The binding constraint is repeat drug response at a level that reaches the brain. A free blood estimate cannot establish that. Prioritize measured brain exposure plus neuron function and survival before asking whether people preserve memory or everyday independence.

[Every selected pair](more_levels/chosen.csv) · [All alternatives](more_levels/every.csv.gz) · [Growth measurements](more_levels/external.csv) · [How often each check passed](more_levels/coverage.csv)

## What did we recover?

The first rule picked the two highest sufficiently different levels within a drug’s estimated free blood concentration. It did that **before** checking for repeats. A single reading at the higher level could prevent a comparison even if two lower levels had plenty of measurements.

We checked for repeats first in a [second analysis](MORE_LEVELS_PLAN.md). Using only the level, blood estimate and plate count, we kept the highest repeated level and the highest repeated level at most half that high. We preserved every original pair with enough measurements. There were no extra qualifying drugs. This was a check on existing data after seeing earlier results. We didn’t create new samples.

| Question | Count |
| --- | ---: |
| Drugs with two in-range levels before requiring repeats | 11 |
| Original pairs with repeat readings at both levels | 11 |
| Drugs with at least one in-range repeated level | 23 |
| Drugs with two qualifying levels after checking for repeats first | **11** |
| Passed both gene averages on that selected pair | 0 |
| Also passed on every plate and after solvent adjustment | 0 |
| Also cleared the growth check | **0** |

**What if we tried every available pair?** The chart at the top allows a drug to succeed on *any* pair. We found 58 in-range drug and concentration combinations with repeats among 23 drugs. From those we could make 68 pairs across 11 drugs. 0 drugs passed both averages. None passed every plate and solvent adjustment. No drug passed growth too. These comparisons overlap. Each drug counts once, even if many combinations succeed.

**How much is missing?** We had nearby growth measurements for both selected levels for 7 of 11 drugs. We required two distinct readings at or above 80% of control. 3 passed that check and 2 also had support from another screen. Allowing any pair raised those counts to 7 and 7. That is a coverage result, not a safety guarantee. Most growth data come from cancer cell lines. We used [PRISM](../wider_plates/PLAN.md) first and cross-checked [NCI and CTRP](../growth_panels/PLAN.md) and [Sanger GDSC](../growth_transfer/PLAN.md). We retained conflicting measurements and unknown values.

The blood estimates are screening limits. They don’t tell us the sustained unbound concentration in tissue or the free fraction in each lab. We kept the [parent identity and exposure rules](REPEAT_PLAN.md). We included research compounds and drugs outside the original product lists. The larger counts on this page do not replace the [original medicine decisions](../../../README.md).

## Does ParticleGAN help choose the next lab measurement?

**At one level we could test many more compounds.** The model and the direct average each found 1 repeat signals in ten. We still need to know whether the drug can reach that level and keep cells healthy.

We applied the [difference between people with and without Alzheimer’s aged 80 and older](CONTEXT.md) with men and women weighted equally to 24-hour drug measurements in neural progenitor cells. We compared the average directly, the same compression without a generator, our [ParticleGAN 0.19.0 Unified v21 model](LABELS.md) and an equal mix. All used the same 940 genes. A larger score means gene activity shifted farther away from the reference disease or maturation pattern. Each drug got one chance at its highest repeated level up to 10 µM, even if it exceeded the exposure estimate.

Of 1,379 compounds, 137 passed the direct threshold on the remaining plates. Ten at random would find about 1.0. The top tenth includes 138 compounds. A rank correlation of 1 means the order repeats exactly, 0 means no consistent ordering.

| First-plate method | Hits in 10 | Hits in top tenth | Rank correlation | 95% range |
| --- | ---: | ---: | ---: | ---: |
| Direct average | 1 | 24 | 0.137 | 0.082–0.188 |
| Compressed average | 2 | 18 | 0.125 | 0.067–0.178 |
| ParticleGAN 0.19.0 | 1 | 20 | 0.120 | 0.061–0.172 |
| Direct + ParticleGAN | 1 | 24 | 0.135 | 0.078–0.187 |

The change in rank correlation for ParticleGAN versus the direct average was −0.017 (−0.045 to +0.010). We used 2,000 paired resamples of chemical groups, keeping the rankings fixed before resampling. The target is the direct score, which can favor the direct method. [Different targets and other thresholds](repeated/agreement.csv) are reported separately.

Only one of the first ten ParticleGAN picks was within the blood estimate. That compound, topiramate, missed the later threshold. Eight lacked a free exposure estimate. The lone repeat in ten, BRD-K69458799, lacks a matched growth check here.

To avoid comparing a drug on an easy plate with one on a hard plate we also compared compounds at the same level on the same plates. Across 17,560 such comparisons in 94 groups (1,046 compounds), ParticleGAN got 52.5% of the order right, the direct average 52.9%. Each group’s weight was its number of compounds. Guessing gets 50%. The pairs reuse compounds. [Matched results](repeated/same_summary.csv) · [Every first choice](repeated/leaders.csv) · [Missing data and checks](repeated/support.csv)

## What if we haven’t measured the drug yet?

We gave [Google’s CellGemma](https://huggingface.co/google/cellgemma-e4b) the drug, exact chemical structure, concentration and starting cell patterns, including one from ParticleGAN. We used its probabilities for the first predicted gene going up or down, subtracting a blank. We scored the weaker of the two responses. An exact match here identifies a structure in the screen. It does not guarantee an available formulation or rule out overlap with CellGemma’s training data.

| Same drugs and concentrations | Drugs | Later positives | ParticleGAN on first plates, hits in 10 | CellGemma with ParticleGAN, hits in 10 |
| --- | ---: | ---: | ---: | ---: |
| [Original repeated pairs](repeated/cell_agreement.csv) | 11 | 0 | 0 | 0 |
| [After checking coverage first](more_levels/performance.csv) | 11 | 0 | 0 | 0 |

Here a hit only requires the direct score to clear the threshold at both levels on the other plates. It can fail the original plate or a growth check. The rank correlations after recovery were 0.482 (−0.254 to 0.972) using first measurements and 0.145 (−0.766 to 0.738) with CellGemma.

There were no later positives to recover. A list of ten would also include almost every drug. Removing the one comparison that shared a plate across levels left ten and still no positive. These data can’t distinguish methods by their hit counts. The [separate neural matching study](PREDICTIONS.md) asks whether we can identify a drug at all. [Every rank](more_levels/review.csv) · [All concentrations](more_levels/recovered.csv)

## Verify the numbers

We started with 2,629 drug and concentration combinations. After withholding development drugs and unresolved identities we had 2,075 combinations for 1,386 drugs, covering 11,748 drug, level and plate readings. The same physical plate can appear for several drugs. We used the same detection checks and hash order for every rule. First and later describe the split, not calendar order. Plates can share a cell line and lab. No extra patient or donor is implied.

We fixed the [thresholds](repeated/cutoffs.csv) on separate compounds. The original analysis has a [plan](https://github.com/difflabai/alz-perturb-gan/commit/d261b21fc4e1953961d46dad6cbb71ae5872387e), [first-plate predictions](https://github.com/difflabai/alz-perturb-gan/commit/13fda66a7b7458a181d89cb08a5493cf6319721b), [CellGemma outputs](https://github.com/difflabai/alz-perturb-gan/commit/11fe28f1308369f7fbb2e58d90ae1851d820da0c) and [results](https://github.com/difflabai/alz-perturb-gan/commit/4c4eecde2c36e9d345c76dea5d08b7b36bdac5e2). The later [coverage plan](https://github.com/difflabai/alz-perturb-gan/commit/2a6722f6454a91cbe81ee18d9c4056f24bdd4aef) precedes the [recovered roster](https://github.com/difflabai/alz-perturb-gan/commit/db40285835b587ec3c309b3d430f17e005117d05), [plate checks](https://github.com/difflabai/alz-perturb-gan/commit/087a05d2ece32f46ba0091505e0e0a50624eed5b) and [additional model outputs](https://github.com/difflabai/alz-perturb-gan/commit/714427fc17d1e183e02111051b3c8836d8619533). It is a sensitivity analysis, with the earlier results known.

Use the [project environment](../README.md) and set LUNG, BONE and NEURON to the three checkouts. For a full data replay, set LISTED and WIDE to the caches from [individual wells](../individual_wells/REPLAY.md) and [wider plates](../wider_plates/REPLAY.md), GEMMA to the [pinned local snapshot](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) and CACHE to a private working directory outside the checkout. Run from this folder. The saved scores and measurements suffice for the checks before the blank line.

```sh
export PYTHONPATH="..:../trial_effects:$LUNG/research/treatment:$LUNG/research/treatment/trial_effects"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B repeat_roster.py --check
python -B repeat_test.py --check
python -B repeat_checks.py --with-cell --check
python -B more_select.py --check
python -B more_checks.py --cell --check
python -B levels_chart.py --check
python -B -m unittest test_repeat_plates test_more_levels

python -B repeat_measures.py "$LISTED" "$WIDE" --check
python -B repeat_open.py "$LISTED" "$WIDE" --check
python -B repeat_cell.py "$GEMMA" "$CACHE/paired" --check
python -B more_cell.py "$GEMMA" --cache "$CACHE/recovered" --check
```

The last two commands rerun inference where needed on a fresh cache. The original and recovered comparisons share exact outputs when their inputs match. [Recorded settings](repeated/cell.json) · [Additional vectors](more_levels/cell.json)
