# Could ParticleGAN ever have found the lab hits we missed?

**Neither familiar tau hit could reach our original top five.** Nifedipine and daunorubicin passed both later checks. No mix of our 16 scores could put either in its group’s top five. Nine other familiar compounds still have unclear results.

**What to change** · Give compounds with prior human experience their own shortlist before choosing what to measure. Hold their chemical relatives out of training. Repeating this search with the same scoring rules would leave 63 of 115 known lab passes out of reach.

![Of 115 lab passes, 52 could reach the first five in their group. Starting lists included 39 passes. Extra ParticleGAN proposals added none. The final list kept 11.](../../../docs/attainable.svg)

## What blocked the familiar hits?

We looked separately at the [15 exact matches](attainable/familiar.csv) to a phase 4 record or an earlier list. “Familiar” means one of those matches. It says nothing about current supply. Fourteen rivals had strictly better scores than daunorubicin on every input. A fifteenth could beat it on a tie. Three individually better compounds outranked nifedipine. Two more groups of four rivals each guaranteed at least one extra compound ahead. So even the best choice of weights could not reach either compound.

The tau and interference readings come from one experiment. Nifedipine also has an [exposure problem](RECHECK.md) relative to a [reported human blood level](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=ca5b0178-4e5f-4077-ada5-7058b0a03858). Neither result shows better memory or daily function in people with Alzheimer’s. We would need independent evidence for neuron function at a credible exposure with acceptable harms.

## How we separated a problem with the inputs from a problem with learning

We reserved four groups of chemical families. We gave each compound 16 scores predicting the [follow-up tests](COMPONENT.md) and compared it only with the others in its held group. Our original search picked five per group. We asked if **even one** combination of weights could bring each candidate into the first five. The weights could favor any score but could never turn a low value into a high one. Each compound got its own best chance, with hindsight.

| What the test counts | Lab passes |
| --- | ---: |
| Confirmed across all 972 compounds | 115 |
| Still possible after counting individually better rivals and ties | 69 |
| Proven possible under some mix of scores | 52 |
| On any of the 256 initial lists | 39 |
| On an initial list or one of 768 original ParticleGAN proposals | 39 |
| Chosen for the final 20 with ParticleGAN 0.19.1 | 11 |

**13 passes were possible but absent from every starting list and original ParticleGAN proposal.** The other gap is selection. Being in a proposal does not guarantee a place on the final list. An individual proof does not mean one shared rule could recover every pass. Of 327 unresolved compounds, 61 could have been chosen. Nine of the original 20 choices remained unresolved.

We proved the result for all 972 compounds, including those with missing lab results. [141 could make the cut](attainable/summary.csv). The stronger check excluded 67 additional compounds that the old test could not rule out. For 4 successful weight vectors, the cutoff depended on our usual tie order. Other weights might avoid that tie.

## Could four inputs help the generator?

**No new compound reached the first five.** We retrained [ParticleGAN 0.19.1](https://pypi.org/project/particlegan/0.19.1/) using the four ways of changing weights that moved the training scores most. These captured 94.5% of the variation on average. Across 768 full-data proposals, all 53 compounds were already on a starting list. No previously identified compound with a pass appeared among those proposals.

The new search kept 18 of the old 20 choices. One additional pass came with one fewer unresolved result. Eight choices remain unclear, including INCA-6. The same network before training found one more pass. The paired 95% interval for the change in hits was -2 to +2 over 10,000 resamples of chemical families. None of this establishes treatment benefit.

Each cell below shows **passes / unclear results** in 20 choices. We kept the same four held groups throughout.

| Training families | Old search | Four inputs |
| --- | ---: | ---: |
| Quarter | 9 / 7 | 8 / 9 |
| Half | 8 / 10 | 8 / 10 |
| All | 11 / 9 | 12 / 8 |
| All, shuffled | 4 / 9 | 4 / 9 |

| Full training comparison | Passes / unclear |
| --- | ---: |
| One round | 11 / 8 |
| Seed 22 | 12 / 8 |
| Seed 251 | 12 / 8 |
| **Four rounds, both seeds** | 12 / 8 |
| Same networks before training | 13 / 7 |
| Resample and add noise | 13 / 7 |
| Fitted normal distribution | 12 / 8 |
| Random forest for a complete pass | 12 / 7 |
| Random forest for the weakest test | 11 / 7 |

We trained for 1,200 updates in each of four rounds with two seeds, keeping 24 examples each time. All 128 trained runs completed across four groups, including the smaller sets and shuffled controls. In the full comparison the optimizer used the alternate matrix calculation on 53 of 38,400 updates. The [22 comparisons](directions/tests.csv) did not satisfy the [rule for proceeding](DIRECTIONS_PLAN.md). The original search and the new one have overlapping ranges when unresolved results are allowed to pass.

## What is a proof here?

* **Possible.** We saved a set of integer weights, each zero or positive. We check every competitor with exact integer sums. At most four can be ahead. Exact ties favor the earlier chemical key. The recorded position is one example and need not be the best position.
* **Excluded.** Sometimes no single rival is better on every score, but a weighted average of several rivals is. At least one must then finish ahead. We also allow a tie only if an earlier rival has positive weight. The verifier tries every way four rivals could cover the certified groups. If four cannot cover them, the top five is impossible.
* **Scope.** The proof covers unrounded training ranks for the 16 original inputs under nonnegative weights. It does not apply to [negative weights](SIGNED.md), new inputs or a different roster. We compared the result with all [4,096 previous lists](attainable/audit.csv) using these inputs and the actual unshuffled choices. Every selection had a feasible certificate. We knew earlier outcomes, so this is retrospective development.

[Proof plan](ATTAINABLE_PLAN.md) · [Proofs before joining outcomes](https://github.com/difflabai/alz-perturb-gan/commit/4fe7c0df978ce2865f664fbc380d63c122650605) · [Familiar compound details](attainable/evidence.csv) · [New search lists before grading](https://github.com/difflabai/alz-perturb-gan/commit/c536f036b28e96e9f17e59046ea81757b6883ae9) · [Full results](directions/orders.csv.gz)

## Reproduce

In this directory, use the [treatment environment](../requirements.txt). The first command checks the certificates without calling a solver. The third rebuilds them with SciPy. Keep the [cross-project roots and single-thread settings](RIDGE.md) for the four-input replay.

```bash
python -B attainable_verify.py
python -B attainable_eval.py --check
python -B attainable_search.py --check
python -B -m unittest test_attainable
python -B directions_rank.py --check
python -B directions_eval.py --check
python -B -m unittest test_directions
```

For a fresh training check use the released wheel in `WHEEL`. From here, run the following before repeating the last three checks.

```bash
for fold in 0 1 2 3
do
    python -B directions_fit.py "$WHEEL" directions/draws "$fold" --check
done
```
