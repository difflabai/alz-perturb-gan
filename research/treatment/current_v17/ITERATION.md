# Did ParticleGAN learn to make better picks from its own results?

[What happened when we allowed negative weights?](SIGNED.md)

**Extra training rounds left nine tau results unclear.** ParticleGAN kept 19 of its first 20 compounds. Eleven passed after one or four rounds. A random forest got 12 passes and seven unclear results. No new medicine emerged.

![Eleven of 20 passed after one or four rounds and nine remained unclear. A random forest had 12 passes, seven unclear and one failure.](../../../docs/iteration.svg)

**Why did so little change?** With only positive weights, 44 of the 115 clear passes could never enter a top five. Other compounds beat them on every input. [What limited the search?](CHOICE.md)

**The latest release fixed the crash and kept all 20 picks.** With every training family available, 11 passed both tau lab checks. A simpler rule found 12. [Check the ParticleGAN 0.19.1 replay](RIDGE.md)

## What passed?

All 20 changed the [tau signal](https://pubchem.ncbi.nlm.nih.gov/bioassay/1460). For nine the [interference test](https://pubchem.ncbi.nlm.nih.gov/bioassay/1463) could not rule out a misleading signal. Eleven passed and also cleared the first screen. The two tau readings come from one experiment. **We need a clear control for the other nine.** None of this tests memory or everyday independence.

The new pick (PubChem substance 26753213) and the pick it displaced (14736776) both had unclear controls. A match to our earlier list, INCA-6, also had an unclear control.

Of 15 matches to a prior list or phase 4 record, nifedipine and daunorubicin passed both later checks. Neither made our 20. [Nifedipine has an exposure concern](RECHECK.md). [See daily function in people](EVERYDAY.md).

## What the extra rounds bought us

We started with 972 compounds in 482 families. There were 115 documented passes and 327 unclear outcomes. Splitting by chemical family gave us four separate groups to predict. With just five places per group, random picks would average 2.37 passes in 20. These are lab tests we already knew about when planning this retrospective comparison. The model could only use later outcomes from other families during training. We [saved the choices](https://github.com/difflabai/alz-perturb-gan/blob/666c7de23f458652208c652516396f851b45e92e/research/treatment/current_v17/iteration/choices.csv.gz) before grading them.

We gave ParticleGAN 24 good examples of how to weight 16 predictions. Each round, it proposed new weights and we kept the best 24 old or new examples on the training data. We repeated this four times. A separate run used the same number of proposals but always trained on the first 24 examples.

**11 of 32 training runs raised the score. Only 5 raised the number of passes selected in training.** Better ordering below the cutoff could raise a score without improving the first five. We averaged the two winning weight vectors before choosing five compounds for each held group. Of the 20 first-round picks, 19 remained after four rounds.

| Round | New examples retained across 8 runs | Runs with more training passes | Picks replaced since prior round | Held passes |
| --- | ---: | ---: | ---: | ---: |
| 1 | 98 / 192 | 3 / 8 | 2 | 11 / 20 |
| 2 | 96 / 192 | 2 / 8 | 1 | 11 / 20 |
| 3 | 91 / 192 | 0 / 8 | 0 | 11 / 20 |
| 4 | 86 / 192 | 0 / 8 | 0 | 11 / 20 |

Round one is compared with the best starting rule. The eight runs use two seeds for each of four held groups. Reusing data increases the number of computer runs only. Each family is held out once.

## Could we do as well more simply?

The forest predicting the complete result had 12 passes, seven unresolved picks and one failure. After cancelling shared unknowns, the four-round rule could be five passes behind or five ahead of that forest. Dropping compounds with unclear results before ranking would give the model information it could never have at selection time.

| How we chose 20 | Passed | Unclear | Families with a pass | Correct order¹ |
| --- | ---: | ---: | ---: | ---: |
| Starting rule | 11 | 8 | 9 | 90.4% |
| Round 1 | 11 | 9 | 9 | 90.8% |
| Round 2 | 11 | 9 | 9 | 90.3% |
| Round 3 | 11 | 9 | 9 | 90.5% |
| Round 4 | 11 | 9 | 9 | 90.5% |
| Four rounds, no feedback | 11 | 9 | 9 | 89.8% |
| Random weights | 11 | 9 | 10 | 90.7% |
| Small steps | 12 | 8 | 10 | 90.3% |
| Matched spread | 11 | 9 | 10 | 91.2% |
| Original random forest | 10 | 9 | 8 | 93.9% |
| Forest for a complete pass | 12 | 7 | 10 | 91.2% |
| Forest by weakest test | 11 | 7 | 11 | 93.2% |
| Earlier search | 9 | 9 | 9 | 89.7% |
| Earlier 16-input search | 11 | 9 | 9 | 90.4% |
| Shuffled training | 4 | 9 | 4 | 44.7% |
| Seed 22 | 11 | 9 | 9 | 90.3% |
| Seed 251 | 11 | 9 | 8 | 90.3% |

¹ How often a confirmed pass outranked a confirmed failure in another family in the same group, giving half credit for ties. An unclear result earns no pass and stays separate from failures. A family can contribute more than one compound.

**Decision.** Do not promote feedback. It had to gain at least two passes without losing passing families, with a positive lower uncertainty limit and a positive gain even if all unresolved comparisons went against it. It met 0 of 15 [required comparisons](iteration/tests.csv). For the difference in passes between four rounds and one, the middle 95% of 10,000 paired family resamples ran from 0 to +2. Against the complete-pass forest, the range was −6 to +5. These resamples reuse fixed rankings. They cannot tell us how much refitting new data would vary.

**Training size.** With one quarter, one half and all the available training families, the four rounds found 9 passes (7 unclear), 8 passes (10 unclear) and 11 passes (9 unclear), respectively. The same held groups are used each time. Excluding prior network matches left 11 passes. [All methods and subsets](iteration/orders.csv.gz) · [Every pick and outcome](iteration/chosen.csv.gz) · [All changes](iteration/changes.csv)

## Did a software failure explain the result?

**Every full-size run with the real training labels completed on [ParticleGAN 0.19.0](https://github.com/HyperGAN/ParticleGAN/releases/tag/v0.19.0).** One of 224 fits stopped at step 1,096 using half the training families. It completed after the repair. The four-round rule kept the same ordered picks at every training size.

We kept the original results above. A [separate diagnostic](PRECISION_PLAN.md) retried a failed matrix calculation in double precision. [Failure details](numerics/README.md) · [All 224 fits](iteration/precision/fits.csv) · [Graded diagnostic](iteration/precision/tests.csv) · [Proposed change for upstream review](https://github.com/HyperGAN/ParticleGAN/pull/760)

**Check with a known answer.** On one shared artificial problem, the right weights picked five correct examples out of five. Both our starting rule and feedback found four. Reversing the true weights found zero. Feedback still found three with shuffled training labels. Of 10,000 random mixtures, 145 found at least four and 1,002 found at least three. Positive weights can capture part of this artificial pattern by chance. [Control results](iteration/control/random.csv)

<details><summary>Reproduce this comparison</summary>

[Plan](ITERATION_PLAN.md) · [Input predictions](components/inputs.json) · [Weights before grading](https://github.com/difflabai/alz-perturb-gan/blob/666c7de23f458652208c652516396f851b45e92e/research/treatment/current_v17/iteration/weights.csv.gz) · [Scoring code](iteration_eval.py) · [Training progress](iteration/progress.csv) · [Prior comparison](COMPONENT.md)

From this directory, set up [the three projects and the pinned environment](RECHECK_REPLAY.md). Use the released package for the main analysis. The checks use the saved generator draws with the recorded examples and seeds.

```sh
export PYTHONPATH=..:../trial_effects
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0
python -B iteration_fit.py --check
python -B iteration_control.py --check
python -B iteration_precision.py --check
python -B precision_probe.py --check
python -B iteration_eval.py --check
python -B iteration_chart.py --check
python -B -m unittest test_iteration test_iteration_chart
```

Use the [0.19.0 environment](../requirements-0.19.0.txt) for this archived experiment. Add `--refit` to the first two checks to retrain. For the diagnostic, add `--refit --wheel /path/to/particlegan-0.19.0-py3-none-any.whl` to the third check. It verifies the package, applies the [local patch](numerics/pg019-burg.diff) in a temporary copy and retrains only failed runs or those whose starting examples changed. There are 14 generator fits per training split because the feedback and fixed-example searches share the first round. Each fit uses 1,200 updates when it completes. The separate synthetic check uses no assay data.

</details>
