# Can a learned mix of scores beat the starting rule?

**No additional favorable picks.** [What this means for treatment research](RANK_TRANSFER.md) · 22 December 2026 · [Original plan](RANK_TRANSFER_PLAN.md) · [Additional sources and decisions](RANK_TRANSFER_EVIDENCE.md) · [Lists saved before scoring](https://github.com/difflabai/alz-perturb-gan/commit/8afb58a9e7abaf1c963f3dd69de25037eb09faeb)

This was a retrospective test on familiar trials. We kept all 39 drugs from this disease out of fitting and excluded training drugs in the same target or structure family. The rule had 4 places. A drug counted once. The largest eligible study set its score. A second eligible study was a separate test. We counted a signal only for a favorable statistical comparison under the [earlier rules](../trial_effects/SCORING.md). A miss includes an inconclusive test. An unknown means we lack a suitable comparison. The timing of the [extra source checks](rank_transfer/additional_sources.csv) limits what can be inferred. We never trained on the new answers.

## What happened at 1,200 training steps?

The first column of counts uses the original trials as scored in the [shared comparison](../../rounds/2026-12-22-ranking-transfer/round.json). The other columns use the same lists after checking the additional sources. Large means a signal meeting the earlier effect-size screen. Flagged counts each drug once for any earlier warning or at least two extra [study exits after adverse events](COMPLETION.md) per 100. No flag can rule out harms. These labels describe our screening rules.

| Rule | Original signals | Updated signals | Misses | Unknown | Large | Flagged |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ParticleGAN 0.19.1 | Incomplete | Incomplete | — | — | — | — |
| ParticleGAN with precision fix | 1 | 1 | 2 | 1 | 0 | 2 |
| Best starting rule | 1 | 1 | 3 | 0 | 0 | 3 |
| Require a new proposal | 1 | 1 | 2 | 1 | 0 | 2 |
| Average of 24 examples | 0 | 0 | 3 | 1 | 0 | 2 |
| Small local changes | 1 | 1 | 3 | 0 | 0 | 3 |
| Random proposals | 1 | 1 | 3 | 0 | 0 | 3 |
| Trial size | 1 | 1 | 3 | 0 | 0 | 1 |
| Mean difference | 0 | 0 | 2 | 2 | 0 | 3 |
| Ridge regression | 0 | 0 | 2 | 2 | 0 | 3 |
| Long CellGemma answer on generated tissue | 2 | 2 | 2 | 0 | 1 | 2 |

**The two-seed release ranking is missing.** Seed 22 failed at step 9. Changing how distances are measured let it finish, but seed 251 then stopped at step 334. The [precision safeguard](RANK_TRANSFER_PRECISION.md) let both finish. With both changes the first pick switched to raloxifene. We keep the release failure in the results.

The starting rule averaged the first CellGemma position over all three tissue inputs. We trained on 11 drugs with known results, including three signals. A shared family removed four COPD records. This left just five COPD comparisons and one fracture comparison. The lone fracture pair got half the training weight. The starter and both repaired choices already ordered 100% of those comparisons correctly. The generator won on score separation with proposals 18 and 6. Nothing in the training score rewarded avoiding a harmful drug.

With updated trial labels the starting rule ordered 30 of 49 opposing pairs in different families correctly. The precision model got 38 and the existing long CellGemma answer with generated tissue got 47. The precision list found one signal at every checkpoint. The first pick changed from elenbecestat before training to valproate at 300 updates and galantamine at 750, 1,200 and 3,000. Seed 251 alone put valproate first. Removing the six generated-tissue scores kept the same four drugs, swapping second and third. COPD alone found one signal, fracture data alone none, and the target-only scores none. Shuffled training failed on the release. The precision check of the shuffle found none.

No pick passed the larger-effect screen. The earlier review flagged one drug for serious adverse events. One other had excess exits. Two had no exit test in the registry. The [separate paper review](rank_transfer/followup.csv) was done after ranking. A single repeat was available among our four picks and it fell short. Across [all 53 studies](rank_transfer/trials.csv) two tests passed, 36 missed and 15 were unclear. Averaging the fraction of favorable results per selected drug gives 12.5% to 37.5% depending on unresolved results.

A single uniform draw of four had a 19.7% chance of finding at least one recorded signal. Compared with the starter the observed gain was zero, from zero to one if unknowns change. Dropping one family at a time kept the observed gain at zero. The existing long answer had one more signal. Its lead ranged from zero to one allowing for missing results or dropping a family. The precision check beat two of 22 required comparisons and three of 24 with added controls. Neither seed found an extra signal.

[Every ranking](rank_transfer/predictions.csv) · [Trial details by drug](rank_transfer/parents.csv) · [First-study checks by rank](rank_transfer/review.csv) · [List comparisons, ties and missing outcomes](rank_transfer/differences.csv) · [Decisions](rank_transfer/decision.csv)

## What did ParticleGAN learn?

We tested the same idea as a game controller search. Start with 64 ways to combine 16 scores. Rank them on examples from two diseases. Teach ParticleGAN to propose rules like the best 24. Keep the best proposal only if it improves the ordering of the training examples or breaks a tie by separating their scores. With each of two seeds we checked 24 new rules after 0, 300, 750, 1,200 and 3,000 steps. Average the chosen directions to get the final ranking. The random and local searches had the same budget. No drug benefit or risk is generated by the model.

* **Inputs.** The [16 inputs](rank_transfer/features.csv) use a drug’s target and [previous CellGemma outputs](FULL_DECODER_PLAN.md) at a nominal 1 µM prompt. The three tissue sources are generated, measured and compressed. The prompt is a model setting. It says nothing about the level reached in a patient. See the [release replay](RELEASE.md). We reused saved inference and trained new preference generators with ParticleGAN 0.19.1 and the ALZ unified_v17 recipe.
* **Comparability.** Pair favorable drugs with misses in the same training disease across different families. Give each ordered family pair equal weight within the disease. Give each disease half the total. Scale inputs using the available scores in each disease without reading its outcomes. The test is whether the search adds a signal over every required control, even under unfavorable assumptions about different unknown drugs, without adding warnings or unknowns. Both seeds must improve on the starter. Fractional credit for boundary ties left the main signal count unchanged. All comparisons share drugs, and neither runs nor pairs add participants.
* **Fit failures.** 11 of 14 release fits finished. 13 of 14 finished after the [spacing change](RANK_TRANSFER_FIX.md). All 10 [scheduled precision reruns](RANK_TRANSFER_PRECISION.md) finished, including those with both changes. We replayed 175 saved generator states and evaluated 520 lists twice. The proposed fixes are isolated in [PR 766](https://github.com/HyperGAN/ParticleGAN/pull/766) and [PR 767](https://github.com/HyperGAN/ParticleGAN/pull/767). The diagnostic versions cannot replace an incomplete primary result.
* **Known answer.** We reused the same [artificial test](rank_transfer/synthetic.csv) across projects. Seed 22 stopped at step 3 on the release. With the precision fix, pair ordering accuracy on 160 artificial examples was **87.8% before training, 87.6% after 300 steps, 84.2% after 750, 85.0% after 1,200 and 86.6% after 3,000**. The best starter got 81.2%, averaging the top 24 got 88.8%, and ridge regression got 97.7%. An untrained generator still benefits from selecting proposals on the training pairs. This check shows why we need to measure the extra value of training even when the selected rule beats a single starter.

## Reproduce the calculation

From this directory use Python 3.11 and the [treatment requirements](../requirements.txt). Obtain the original [release wheel](https://pypi.org/project/particlegan/0.19.1/) for verification even when ParticleGAN is already installed. The check loads model arrays without pickled objects. It replays the saved draws and every ranking in a fresh process and checks the original and amended counts. No patient data or accelerators are required.

```sh
set -e
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
unset MKL_CBWR
export PYTHONPATH=..:../trial_effects
work=$(mktemp -d)
python -m pip download --no-deps --only-binary=:all: -d "$work" particlegan==0.19.1
wheel="$work/particlegan-0.19.1-py3-none-any.whl"
python -B transfer_inputs.py --check
python -B rank_transfer_rank.py --wheel "$wheel"
python -B rank_transfer_eval.py --check
python -B rank_transfer_followup.py --check
python -B -m unittest test_rank_transfer
```

To repeat the training from the other two studies, continue in the same shell. The first command compares the data to the three pinned GitHub commits. The next four commands fit both seeds and save results outside this repository. The diagnostic scripts copy the Python files from the verified wheel to new directories, change one module, and check every source file before importing the model. Each fit uses one CPU thread. Reproducing weights exactly also depends on the numerical environment. The last command compares new fits to the published records without overwriting them.

```sh
python -B transfer_inputs.py --remote --check
python -B rank_transfer_fit.py "$work/release" --wheel "$wheel"
python -B rank_transfer_patch.py "$wheel" "$work/pg766" --prepare --models "$work/spacing"
python -B rank_transfer_precision.py "$wheel" "$work/pg767" precision --prepare --rerun "$work/release" "$work/precision"
python -B rank_transfer_precision.py "$wheel" "$work/both" combined --prepare --rerun "$work/spacing" "$work/combined"
python -B rank_transfer_rank.py --wheel "$wheel" --from-fits "$work/release" "$work/spacing" "$work/precision" "$work/combined"
```

[Inputs and exclusions](rank_transfer/sources.json) · [Pair weights](rank_transfer/training_pairs.csv) · [64 starting rules](rank_transfer/starts.csv) · [Training log](rank_transfer/runs.csv) · [Every proposed vector](rank_transfer/proposals.csv) · [Chosen weights](rank_transfer/preferences.csv) · [Output hashes](rank_transfer/audit.json)
