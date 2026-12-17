# What did 3 more comparisons tell us?

**We could compare seven medicines at levels within our blood estimates, up from four.** None passed the gene test. Seven medicines were too few to compare lists of ten.

![The number of medicines we could compare within the estimated range went from 4 to 7. None cleared both checks.](../../../docs/paired-levels.svg)

**This is a test of how we rank medicines.** We checked two levels in neural precursor cells. The goal was to use measurements in other cell types to predict which medicines would consistently move gene activity away from a pattern seen in disease. The cells cannot tell us whether a drug helps with memory or independence.

## How we found more comparisons

| Step | Medicines gained | Running total |
|---|---:|---:|
| Earlier pairs within the estimated blood range | — | 4 |
| Select the levels within that range first | 3 | 7 |
| Include medicines missing an older model prediction | 0 | 7 |

Decitabine, idelalisib and vorinostat each had a lower pair we could use. For decitabine, the old pair went up to 1.11 µM. With a blood estimate of 0.644 µM, we could use 0.12 and 0.37 µM instead.

We checked all the observed levels before choosing a pair. Both had to fit under the lower estimate of the peak amount of unbound drug in blood. We picked the highest two qualifying levels at least twofold apart, using what was measured without looking at the effect. The two levels needed repeats at 24 hours in the target and in at least three other cell types. The concentration in the lab can differ from the free amount at the site of disease.

Only seven medicines from six chemical families qualified. None passed. We can’t use seven medicines to compare ten picks, and these cells cannot tell us whether a drug preserves memory.

## Did ParticleGAN make better choices?

For every medicine at least one reading went in the wrong direction or showed no change. A first reading in another cell type could not settle the question here. Among the original 183 gaps, 170 lacked even a repeated common pair under 1.25 µM. Eleven had a pair only above our blood estimate. Two needed a reliable estimate or an identity check. We would need measurements in neural cells at credible concentrations and evidence that nerve cells keep working.

No. We report the [full ranking](results.csv) for completeness. Seven drugs from six families cannot support a ten-place comparison. Three growth checks used separate readings. Four would have counted a single reading twice.

We trained on 56 different compounds with no listed chemical family in training. ParticleGAN proposed combinations of 16 inputs describing the responses of other cell types, the generated disease pattern and the two levels. [Both searches](search.csv) ran for 1,200 steps. We retained the same donor data, direct comparisons and concentrations across rules. Only one medicine still qualified after excluding projects shared with the target. Its sign agreed. This cannot validate use of another cell type.

## Did that close any of the original 183 gaps?

**No.** All 7 already had an answer under the original rule. The earlier screening test and this comparison have different requirements for repeated measurements and other cell types. The number we can compare across cell types is not a count of newly qualified treatments.

* Without the blood restriction we went from 17 to 20 medicines by dropping the need for an old prediction. Of the 3 additions, 3 had been missing in the original treatment search. None of the additions repeated the gene signal.
* Of the 183 originally incomplete comparisons, 170 lacked a common pair with repeats up to 1.25 µM. 13 had a pair. For 11 the pair exceeded the estimate and for two we lacked a usable limit.
* 22 of the gaps could change the [comparison between older lists](https://difflabai.github.io/copd-perturb-gan/searches/#differences). This work settles none of them. Measurements at the wrong levels cannot supply a missing test.

[Every medicine](all_drugs.csv) · [Observed results](outcomes.csv) · [All 44 methods](results.csv) · [Uncertainty](intervals.csv) · [Shared picks](overlap.csv) · [Design](PLAN.md) · [Reproduce](REPLAY.md) · [Earlier comparison](../matched_cells/README.md)
