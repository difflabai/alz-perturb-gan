# Can we predict which group kept more everyday skills?

**We tried 25 more trials and found no reliable shortcut.** ParticleGAN picked the right direction in 13. Its average error was 3.99 points on a 100-point scale. Expecting the groups to do equally well gave 3.89. If we have to choose what to investigate, results from people doing everyday tasks still carry more weight.

![On 25 trials our average error was 3.99 points versus 3.89 for no difference. When we required 20 people per arm in both analyses the errors were 1.86 and 1.85.](../../../docs/outside.svg)

## What changed for the treatment search?

**Keep the existing comparisons at the top.** [Donepezil, galantamine and a rivastigmine patch](DAD.md) give us patient results to check whether a search can recognize a real benefit. In the [vitamin E comparison](VITAMIN.md), the full trial estimated 3.15 fewer points lost than with placebo (95% interval 0.92 to 5.39). The last scheduled visit alone showed a difference of only 1.00. That visit is what the new test used. It is part of the same study. The comparison with memantine remained uncertain.

**One signal worth checking is plasma exchange with albumin.** The trial results led us there. ParticleGAN underestimated the difference, and one of the main outcomes remained uncertain. We see no basis for choosing an infusion or adding immune globulin. This comparison involves repeated procedures and appreciable uncertainty about harms.

### What people experienced in AMBAR

In [AMBAR](https://clinicaltrials.gov/study/NCT01561053?tab=results), people with mild to moderate Alzheimer’s were already taking a stable cholinesterase inhibitor, memantine or both. The trial compared three plasma exchange regimens with a simulated procedure. After 14 months, combining the three treatment groups gave **3.5 fewer points lost** on the 78-point everyday activity scale (95% interval 0.4 to 6.6). The other main outcome, a thinking test, favored treatment by 2.1 points, with an interval from 0.2 worse to 4.4 better. The [paper](https://doi.org/10.1002/alz.12137) found no clear overall advantage for any single regimen on its own.

| Group | Daily activity points lost | Serious event | Did not complete |
|---|---:|---:|---:|
| Simulated procedure | 6.7 (64 people) | 8/79 | 23/87 |
| High albumin with immune globulin | 3.5 (51) | 16/79 | 35/86 |
| Low albumin with immune globulin | 2.0 (57) | 19/86 | 36/92 |
| Low albumin alone | 3.9 (61) | 8/78 | 21/82 |

* **Our test used the first active group.** We predicted a **0.29-point** advantage, similar trials suggested **0.58** and the [reported changes](outside/ambar.csv) differed by **3.2**. The apparent 4.7-point difference with low albumin and immune globulin was outside our primary comparison. The arms share one control.
* **Who was missing matters.** Of 347 randomized participants, 25 never started treatment. The month-14 daily analysis lists 233 people. One person assigned to the control group received active treatment and counted in that group for safety. Compared with the simulated procedure, about **14 more per 100** assigned high albumin plus immune globulin did not complete the study (95% interval 0.2 to 27.6 more). Serious events were about **10 more per 100** exposed (1.2 fewer to 21.4 more). [Unadjusted differences](outside/arm_events.csv) include events of any cause. Neither these differences nor the comparison across the two immune globulin groups isolates a cause.
* **Can we confirm it elsewhere?** In an [earlier small trial](https://clinicaltrials.gov/study/NCT00742417?tab=results), the 15 people with albumin exchange lost 7.1 points by week 44 and 14 controls lost 4.9. Serious events affected 3/19 versus 2/20 in the safety analysis. The procedure differed. A [separate 390-person trial of immune globulin](https://pmc.ncbi.nlm.nih.gov/articles/PMC5409846/) found no improvement in function or cognition over 18 months. In a [different trial stopped early](https://clinicaltrials.gov/study/NCT01524887?tab=results), the high-dose group did worse by 3.9 daily points at nine months (0.3 to 7.4 worse). Only 21 treated and 36 control participants contributed. Serious events affected 5/83 versus 7/83 over the study. There is no independent confirmation of the combined procedure here.

The most useful comparison would separate the contribution of exchange from additional immune globulin, retain follow-up after people stop treatment and measure help needed at home. A change in a test score alone cannot show recovery of lost independence.

## Did the smallest studies hide a useful model?

[We reviewed 38 records](outside/review.csv) from 1,470 registry entries and kept 25 new comparisons with 23 distinct treatment contrasts. We trained on [41 earlier trials](linked/pairs.csv). We used one thinking result from the new trial to predict the difference in daily skills at the same visit. These predictions cannot tell us how an individual will respond.

| Which trials? | Trials | ParticleGAN error | Expect no difference | Use thinking difference directly |
|---|---:|---:|---:|---:|
| All selected | 25 | 3.99 | **3.89** | 4.85 |
| At least 20 per group | 15 | 1.86 | 1.85 | **1.81** |
| At least 50 per group | 10 | 1.18 | **1.13** | 1.41 |
| At least 100 per group | 3 | 0.69 | 0.77 | **0.62** |

These are average misses in percentage points of each scale’s range. The thresholds refer to the smaller reported group in either analysis. Registry totals can exceed the number still providing measurements at that visit. The mix of studies changes across rows. Larger minimums are an exploratory check.

The model missed by **0.11 more points** than predicting no difference (paired 95% interval 0.11 fewer to 0.36 more). Breaking the link between thinking and daily skills in the training data gave **3.85**. The model also fell short in the 13 studies using both ADAS-Cog and ADCS-ADL, with 1.81 versus 1.76 from similar trials. We kept the [individual predictions](outside/graded.csv), [all controls](outside/errors.csv) and [sensitivity checks](outside/influence.csv).

[How we checked the numbers](OUTSIDE_METHODS.md) · [Study design](OUTSIDE_PLAN.md) · [Earlier trials](DAD.md)
