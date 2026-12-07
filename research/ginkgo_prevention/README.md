# Does taking ginkgo for years delay dementia?

Two large trials of the same standardized extract, EGb 761 at 120 mg twice daily, provide no persuasive basis for starting it to prevent Alzheimer’s disease. The French GuidAge trial saw fewer probable Alzheimer’s diagnoses in its final follow-up interval. Through exactly five years, however, its estimated mean time before diagnosis differed by only **−2.4 days** on ginkgo versus placebo. In the US GEM trial, which followed an older population and counted dementia of any type as its primary endpoint, the corresponding estimate was **−6.5 days**. Both estimates are uncertain. [GuidAge randomized trial](https://pubmed.ncbi.nlm.nih.gov/22959217/) · [GEM randomized trial](https://pubmed.ncbi.nlm.nih.gov/19017911/)

### What happened late in follow-up?

GuidAge enrolled people aged 70 or older who raised a memory concern with their physician. Among participants who took at least one dose, 61/1,406 on ginkgo and 73/1,414 on placebo received a probable Alzheimer’s diagnosis (HR 0.84, 95% CI 0.60–1.18). In the last interval, 13 diagnoses occurred on ginkgo versus 26 on placebo. The HR for that interval was 0.49 (0.25–0.96). The prespecified overall test was inconclusive. Late-weighted tests in a subsequent analysis of the same participants produced smaller p-values as the investigators increased the weight on later diagnoses. Selecting people who remained on treatment at least four years also depends on events after randomization. Neither analysis independently confirmed a durable benefit. [Original Tables 2–3 and Figure 2](https://doi.org/10.1016/S1474-4422(12)70206-5) · [Investigators’ subsequent analysis](https://pubmed.ncbi.nlm.nih.gov/26624212/)

GEM enrolled people aged at least 75 with normal cognition or mild cognitive impairment and had a median follow-up of 6.1 years. In the fifth year, it recorded 60 new dementia diagnoses on ginkgo and 51 on placebo. Across the entire trial there were 277/1,545 versus 246/1,524 cases (HR 1.12, 95% CI 0.94–1.33). The same participants’ longitudinal assessments found no slower decline in memory or global cognition with ginkgo. [GEM Figure 3 and Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC2823569/) · [Cognitive outcomes](https://pubmed.ncbi.nlm.nih.gov/20040554/)

![New diagnoses recorded per thousand people at entry for each of the first five intervals of GuidAge and GEM. The final French interval favored ginkgo, while the US trial recorded more events on ginkgo in years three through five.](timing.png)

### Time before diagnosis across the full follow-up window

The restricted mean difference is the area under the ginkgo diagnosis-free curve minus the area under the placebo curve up to the specified month. Positive days favor ginkgo. The curves censor deaths and losses, so these estimates cannot tell us how long participants were alive and living independently.

| Trial and endpoint | Difference through month 48 | Difference through month 60 | Month-60 sensitivity to reading the plot | Month-60 sensitivity including sampling |
| --- | ---: | ---: | ---: | ---: |
| GuidAge, probable Alzheimer’s | −3.1 days | −2.4 days | −5.5 to +0.7 days | −32.8 to +27.9 days |
| GEM, any dementia | −0.5 days | −6.5 days | −9.7 to −3.3 days | −36.7 to +23.8 days |

The French final visit could occur up to month 63, when the curves had fewer people contributing. At month 48 the French risk sets were 911 on ginkgo and 923 on placebo. By month 60 they were 357 and 337. At month 60 the plotted cumulative risks were about 5.7% versus 6.2% in France and 14.6% versus 12.8% in GEM. Reading the lower-resolution French publisher figure separately changed the 60-month area difference by 0.4 days. [French publisher figure](https://ars.els-cdn.com/content/image/1-s2.0-S1474442212702065-gr2_lrg.jpg) · [US publisher figure in the trial PDF, page 7](https://infekt.ch/wp-content/uploads/2013/11/jc_jan09_buehler.pdf#page=7) · [Curve estimates](curves.json)

The sampling sensitivity uses an upper bound on the Greenwood plug-in variance of each restricted mean under independent censoring. For an interval with D diagnoses and E participants still at risk at its end, the variance contribution is at most the square of the calendar time remaining times D/[E(E+D)]. This puts all censoring before all diagnoses for the hazard variance and uses the largest possible remaining survival area. We summed across intervals and arms, applied a normal multiplier of 1.96 and added the plot-reading limits. This deliberately broad calculation was added after scoring. Its interpretation depends on the censoring and large-sample assumptions. [Method and timing](protocol.md) · [Variance and sensitivity estimates](uncertainty.json)

### Could the different dementia definitions explain the last interval?

GuidAge recorded 70 ginkgo and 84 placebo Alzheimer-type cases including mixed dementia across the full follow-up. That is 9 and 11 more than its primary definition. GEM recorded 257 and 220 such cases, leaving 20 and 26 non-Alzheimer cases within its all-dementia total (Alzheimer-type HR 1.16, 95% CI 0.97–1.39). We allowed every allocation of these cases across the fifth interval and the rest of each trial that fits the published counts. [GuidAge results](https://doi.org/10.1016/S1474-4422(12)70206-5) · [GEM diagnostic categories](https://pmc.ncbi.nlm.nih.gov/articles/PMC2823569/#T2)

| Fifth-interval Alzheimer-type diagnoses including mixed cases | Ginkgo, possible count | Placebo, possible count | Extra recorded cases on ginkgo per 100 at entry |
| --- | ---: | ---: | ---: |
| GuidAge | 13–22 | 26–37 | −1.69 to −0.27 |
| GEM | 40–60 | 25–51 | −0.76 to +2.24 |

Thus the French last interval still favored ginkgo after broadening the definition. The US counts allow a smaller reduction or an increase. They cannot establish an independent late benefit. These bounds concern observed case counts per original analysis participant. They leave sampling, missing diagnoses and differences in final visit timing unresolved.

### Could the US and French trials predict one another?

Each model trained on the two arms of one trial and forecast the other. Each source participant contributed one ordered category, specifying when the first diagnosis was recorded or whether none was recorded through interval five. The last category includes people who left before a diagnosis was recorded. There are eight frozen ParticleGAN 0.16.2 fits using the unchanged ALZ formulation, both variants, both seeds and 4,096 draws per arm. For each held trial the target is that trial’s recorded diagnosis yield. The source cohorts, visit schedules and clinical endpoints differ.

| Held trial | Observed fifth-interval ginkgo excess per 100 at entry | Primary model forecast | Primary mean Brier loss | Other trial's arm frequencies | Other trial's pooled frequency |
| --- | ---: | ---: | ---: | ---: | ---: |
| GuidAge | −0.91 | +0.01 | 0.02910 | 0.02878 | 0.02875 |
| GEM | +0.54 | +0.02 | 0.05551 | 0.05689 | 0.05688 |

Lower Brier loss is better. The primary model predicted a difference close to zero in both directions. Its average score improved in GEM but it missed the magnitude of the fifth-interval difference there and the direction in GuidAge. Forecasting recorded diagnoses adds no evidence that the extract preserves memory or daily function. [Frozen rules](protocol.md) · [Both settings, baselines and full results](results.json)

### Safety and scope

GuidAge recorded 76 deaths on ginkgo and 82 on placebo, with 5 versus 3 hemorrhagic strokes. GEM recorded 197 versus 188 deaths and 16 versus 8 hemorrhagic strokes, with similar overall major bleeding. The small stroke counts leave considerable uncertainty. GEM excluded people taking warfarin at entry. These prevention trials assessed a particular standardized extract in people without dementia at enrollment. Treatment of established dementia is a separate question. [GuidAge safety](https://pubmed.ncbi.nlm.nih.gov/22959217/) · [GEM safety and eligibility](https://pmc.ncbi.nlm.nih.gov/articles/PMC2823569/)

### Reproduction

From the repository root use the frozen ParticleGAN environment. Each fit verifies the latest PyPI wheel against the ALZ reference, then checks regenerated weights and ordered counts. For the figure and source checks, put the original GEM PDF (`gem.pdf`), GEM JATS (`gem.xml`), the high-resolution French publisher image (`guid-gr2l.jpg`) and the independently typeset GuidAge annual table (`guidage-table.pdf`) in one directory. [GEM JATS](https://pmc-oa-opendata.s3.amazonaws.com/PMC2823569.1/PMC2823569.1.xml) · [GuidAge annual table, PDF page 16](https://vgares.perso.math.cnrs.fr/docs/These-VG.pdf#page=16)

```bash
python -B research/ginkgo_prevention/check_sources.py /path/to/sources
python -B research/ginkgo_prevention/curves.py /path/to/sources
for held in gem guidage; do
  for variant in primary challenger; do
    for seed in 22 251; do
      python -B research/ginkgo_prevention/fit.py "$held" "$variant" "$seed" || exit 1
    done
  done
done
python -B research/ginkgo_prevention/evaluate.py
python -B research/ginkgo_prevention/uncertainty.py
python -B research/build.py --check
```
