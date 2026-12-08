# Who benefits from a place in memory strategy training?

**The ACTIVE memory course improved performance on a word-learning test. The evidence favors keeping the course available without using this model to decide who gets a place.** At two years, an estimated 7.0 more people per 100 assigned to memory training had a documented gain of at least two words compared with no contact (95% interval 2.3 to 11.7 more). Compared with reasoning training, the difference was 9.1 per 100 (4.5 to 13.6). The test sums recall over three learning trials. A gain of two total words is a study threshold whose importance to daily life is unknown. [Randomized trial](https://doi.org/10.1001/jama.288.18.2271) · [All 2,802 participants by assignment](full_arm_outcomes.csv) · [Center-standardized contrasts and missing-outcome bounds](full_trial_contrasts.csv)

![Memory training yielded more documented gains at two years. Intervals for the memory model's advantage over a lottery at one year included zero in every held sample. Its estimated advantage on everyday problem-solving maintenance at two years was negative.](memory.png)

## What the training changed

ACTIVE enrolled independently living older adults and excluded diagnosed Alzheimer’s disease and substantial cognitive or functional impairment. The memory course taught organization, association and visualization in ten 60–75 minute group sessions over five to six weeks. Some eligible participants were later offered boosters. The comparisons below retain original assignment. They concern access to the course under that trial schedule. [Eligibility and intervention](https://doi.org/10.1001/jama.288.18.2271) · [Memory training and strategy use](https://pmc.ncbi.nlm.nih.gov/articles/PMC3573329/)

| Visit | Documented ≥2-word gain, memory training | No contact | Difference per 100 (95% interval), adjusted for center | Mean difference in change among measured pairs, words |
|---|---:|---:|---:|---:|
| After the course | 136/703 | 97/698 | +5.5 (+1.6 to +9.3) | +1.06 (+0.55 to +1.56) |
| One year | 192/703 | 164/698 | +3.8 (−0.8 to +8.3) | +0.53 (+0.01 to +1.04) |
| Two years | 216/703 | 165/698 | +7.0 (+2.3 to +11.7) | +1.48 (+0.88 to +2.07) |

At two years, 461/703 participants assigned memory and 439/698 controls had both measurements. If every unmeasured change took its least or most favorable binary value, the difference in actual gains could range from 30.1 fewer to 41.5 more per 100. The evidence is firmer for the number of *documented* gains. Missing baseline scores, ceiling effects, alternate test forms and ordinary variation limit the interpretation of change within an individual. Raw scores immediately after the course fell in both groups, by 1.28 and 2.33 words among measured pairs. Comparing people assessed at the same visit accounts for a common change in test difficulty. [Assignment counts and measured changes](full_arm_outcomes.csv) · [Results by baseline score](full_entry_scores.csv) · [Full trial measurement methods](https://doi.org/10.1001/jama.288.18.2271)

## Could a forecast allocate places?

We trained separate models for memory and no contact on 188 and 193 people from three centers in the publisher's first extract. Using only age, baseline word learning and MMSE, we froze both chances of a documented one-year gain before scoring the other three centers. Each rule could offer places to half the eligible people in each center, rounding down. The model ranked people by the difference between its two forecasts. Nobody in the trial received a place based on the model. Real-only logistic regression, lower or higher starting memory scores and a lottery had the same capacity. All comparisons used the same development-only adjustment. [Prespecified test](PROTOCOL.md) · [Original frozen offers](https://github.com/difflabai/alz-perturb-gan/commit/c7fb4ed23e786d75c9dd6f69750770c1cd8c6461)

The initial file contained 1,575 people with all four word-list assessments. We subsequently located a release with all 2,802 participants and a longitudinal functional subset. Before reading the extra follow-up scores we published an extension and froze the original model's predictions in the expanded samples. Each smaller release is a uniquely ordered subset of the larger one using baseline fields alone. All common word-list scores matched after scoring. Of 715 memory or control participants in held centers, 76 lacked a baseline word score and six scoreable records were set aside as published examples. The remaining 633 included all 394 people from the original evaluation. These are held centers of the same trial. [Publisher's three files](https://advstats.psychstat.org/book/data/examples.php) · [Extension](https://github.com/difflabai/alz-perturb-gan/commit/57e3ff2b2803e4d064212e62860250ff808c8853) · [Expanded frozen predictions](https://github.com/difflabai/alz-perturb-gan/commit/1cd8cc6bda959f836850787bf6de0c2a207feca1)

| Held evaluation | Model places | People with a paired one-year score | Additional documented gains per 100 vs lottery (95% interval) | Model Brier error / real-only logistic |
|---|---:|---:|---:|---:|
| First extract | 197/394 | 394/394 | +1.5 (−2.9 to +5.7) | 0.218 / 0.198 |
| Additional people | 118/239 | 88/239 | +3.0 (−2.5 to +8.6) | 0.167 / 0.191 |
| Combined | 315/633 | 482/633 | +2.1 (−1.3 to +5.5) | 0.199 / 0.196 |

In the combined sample, the model shared 225 of its 315 choices with prioritizing lower baseline memory. Its estimated gain over that rule was +1.5 per 100 (−2.3 to +5.2), and over real-only logistic +1.9 (−1.8 to +5.5). It missed the prespecified five-per-100 margin over each comparator. At two years the same offers gave +1.6 per 100 versus a lottery (−2.0 to +5.2). Only 29 of the 239 additional people had a documented one-year gain and 151 lacked a paired score. Allowing those missing outcomes to vary widened the additional-sample contrast with lottery to −29.6 to +33.6. The nominal intervals resample people within center and randomized assignment, holding the learned rule fixed. They do not estimate variation across future centers. [Primary paired comparisons](policy_contrasts.csv) · [Additional people](additional_policy_contrasts.csv) · [Combined comparisons](all_policy_contrasts.csv) · [Coverage](held_coverage.csv)

At 750, 1,500 and 3,000 updates, Brier error on the original held sample was 0.229, 0.227 and 0.218. Restoring the final generators and drawing again gave 0.217. The two formulation settings gave the same forecasts to the archived precision. On the additional people, a constant development-arm forecast scored 0.167, essentially tied with the model. Neither seed count nor synthetic sample size contributes to the number of people tested. [Original errors](errors.csv) · [Additional errors](additional_errors.csv) · [Combined errors](all_errors.csv)

## Did the choices help with everyday problems?

The Everyday Problems Test asks people to use everyday materials to solve structured problems, scored from 0 to 28. In the longitudinal subset, 274 memory and 267 control participants had scores. At two years, 146/274 and 158/267 respectively maintained or exceeded baseline. The center-standardized difference in mean change was −0.28 points (95% interval −0.75 to +0.19). This subset captures people with long follow-up. The extract lacks individual adverse events and observations of independence at home. [Functional outcomes](function_outcomes.csv) · [Functional contrasts](function_contrasts.csv)

Among 272 of those people in held centers, the model allocated 135 places. Compared with a lottery, the estimated change in two-year problem solving was **−0.44 points** (−0.77 to −0.11). The estimate for maintaining one's starting score was −11.7 per 100 (−20.3 to −3.2). After an exploratory adjustment using baseline problem solving and other predictors trained only in development centers, the estimates were −0.37 points (−0.70 to −0.04) and −5.7 per 100 (−11.3 to −0.1). Direct standardization within assigned-place groups gave −0.46 points and −6.5 per 100. At the sixth assessment the adjusted change contrast was −0.25 points (−0.64 to +0.14). This selected-subset comparison was specified after the first memory analysis and before viewing functional outcomes. Its intervals are nominal across multiple comparisons. It argues against choosing people by this memory forecast. A trial assigning places by a model would be needed to establish the consequences of that policy. [Assignment and baseline scores in each subgroup](function_cells.csv) · [Imbalance checks](function_sensitivity.csv)

The full ACTIVE trial reported less difficulty with self-rated instrumental activities at ten years for memory training versus control (effect size 0.48, 99% interval 0.12 to 0.84). In a separate randomized trial of 60 older adults with subjective memory complaints, seven weekly sessions of strategy training improved self-rated personal memory goals more than an active comparison course. Among completers, 76% versus 23% met the investigators' improvement criterion at six months. General memory complaints did not differ. For a service considering strategy training, personally chosen tasks and directly measured function are appropriate outcomes alongside word learning. None of these comparisons identifies a subgroup for whom the course prevents Alzheimer’s disease. [ACTIVE ten-year follow-up](https://doi.org/10.1111/jgs.12607) · [Independent trial and goal ratings](https://doi.org/10.1017/S1355617718000619)

## Reproduction

The data are from Zhang and Wang's public teaching releases of ACTIVE. The download verifies the checksum of each source. Two seeds and both ALZ Unified v17 settings in each trial arm produce eight fitted models using the verified ParticleGAN 0.16.2 release. The scripts below compare saved arrays, forecasts and estimates on rerun. The study archive provides the trial documentation. [Teaching release](https://advstats.psychstat.org/data/example.php) · [Trial archive](https://doi.org/10.3886/ICPSR38821.v1) · [ALZ formulation](../replication_priorities/inputs/formulation.json)

```sh
python -m pip install -r research/active_memory_places/requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B research/active_memory_places/fit.py /tmp/active-memory --jobs 8
for script in predict evaluate expanded transfer function_check; do
    python -B research/active_memory_places/"$script".py /tmp/active-memory
done
python -B research/active_memory_places/plot.py /tmp/active-memory/memory.png
```
