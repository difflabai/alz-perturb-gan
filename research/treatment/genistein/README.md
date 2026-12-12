# Genistein and memory in prodromal Alzheimer’s disease

[The cross-project model check](https://github.com/difflabai/osteoporosis-perturb-gan/blob/c49c502/research/treatment/genistein/model/README.md) gave no additional support for genistein. Both measured and ParticleGAN neuronal directions gave negative scores at 10 and 50 nM. The separate culture benchmark identified one concentration out of four. This does not resolve the clinical reporting questions.

**Ask the investigators to clarify two cognitive outcomes and the assay change.** The [GENIAL paper](https://doi.org/10.1186/s13195-022-01097-2) contains a signal for slower cognitive decline worth checking in a larger trial. It does not establish a benefit in memory, independence or time to dementia. [Draft inquiry](share.md) · [Analysis plan](PROTOCOL.md)

This question arose after a [COPD model comparison](https://github.com/difflabai/copd-perturb-gan/tree/96528d5/research/treatment/decline). Our calculations below use published summaries in people with prodromal Alzheimer’s disease. The airway model cannot predict an individual's cognitive response.

## What can be reconstructed?

The study randomized 14 participants to genistein and 13 to placebo. Its flow diagram reports 13 and 11 completers respectively. We read the coordinates of the **group estimates** in Figures 3 and 4 from vector paths in the original PDF. Individual trajectories, full covariances and event times are unavailable. We cannot do the planned individual resampling on those panels. The exception is the binary verbal-learning check, for which counts suffice.

* All nine estimated differences in change in [Figure 4](plots.csv) favored genistein. Eight of the nine genistein trajectories went down. For example, MMSE changed by approximately −1.85 versus −4.91, a difference of +3.06. The groups started at different levels. In two tests the treated group ended below placebo despite less decline. The displayed P values concern the comparison at the end of follow-up. They range from 0.196 to 0.999. The horizontal labels are 0 and 12, while the caption refers to 6–12 months. The same participants contribute to multiple outcomes, so a count of nine favorable directions is not nine independent tests.
* The [separate delayed Rey result](delayed.csv) is the strongest reported signal (P = 0.002). Figure 3 labels the measure as dichotomized and the axis as logit. Its plotted endpoints near +22 and −10 are extreme on that scale. A threshold, cell counts, handling of a possible empty cell and a model specification are necessary to interpret it. A simple Holm check gives P = 0.018 if there were nine planned comparisons, or P = 0.022 if all nine Figure 4 panels and both binary analyses are counted. The latter mixes different contrasts. These are [sensitivity calculations](adjustment.csv) on published values. They cannot validate the model or resolve how many analyses were attempted.
* Direct verbal learning, TAVEC, was separately split into improved versus unchanged or worse. The narrative implies 7/13 versus 1/12, with a two-sided Fisher P of 0.0302. Using 1/11 to match the flow diagram gives 0.0335. Either interpretation misses correction across the nine outcomes. Removing one improved treatment recipient gives P = 0.069. Assigning both missing placebo participants an improvement and the missing treated participant no improvement gives 7/14 versus 3/13, P = 0.236. [Counts](verbal.csv) · [Omissions](omissions.csv) · [All allocations for the missing outcomes](missing.csv)

The arm-specific prediction of any TAVEC improvement reduced the binary mean squared error from 0.229 to 0.191 under the narrative counts and from 0.232 to 0.196 under the flow counts. We left one person per arm out at a time, weighting the arms equally. This is a check on the same selected binary outcome, with the same small number of improvements. It cannot identify responders.

The paper also describes an exploratory, unvalidated combined score. Adding the nine plotted differences in change gives about 45.3 in mixed units. The authors report 41.06. The plots may use different components, participants or model estimates than the composite. Assuming 13 versus 12 observations and a Welch test reproduces a P near 0.027 compared with the reported 0.028. This coincidence cannot establish how the analysis was conducted. [Alternative calculations](sum.csv)

## What still needs confirmation?

The [registered primary measure](https://clinicaltrials.gov/study/NCT01982578) is a change in CSF amyloid. The article describes amyloid PET as primary and reports no clear global effect. The authors report an anterior cingulate finding without correction across all regions. The accessible registry has no results table. We could not verify a dated amendment reconciling the endpoints. The [later publication](https://doi.org/10.3233/JAD-240308) is labeled a review by its publisher. Its public abstract does not supply a separate randomized cohort or arm-level dementia events. We cannot estimate time to dementia from that source.

A [later protocol](https://pmc.ncbi.nlm.nih.gov/articles/PMC13747272/) and [registration](https://clinicaltrials.gov/study/NCT07385937) name the integrated Alzheimer’s Disease Rating Scale at 18 months, combining cognitive and daily activity measures. The planned enrollment is 150. There were no posted results in the [records we examined](registry.csv). That trial asks a question closer to our decision. The two trials have different exposures. The earlier study measured plasma genistein after hydrolysis, including conjugates. A high total concentration cannot demonstrate active brain exposure or adequate tolerability over years.

## Replay

Save the [source PDF](https://pmc-oa-opendata.s3.amazonaws.com/PMC9635167.1/PMC9635167.1.pdf) unchanged and the [first](https://clinicaltrials.gov/api/v2/studies/NCT01982578) and [second](https://clinicaltrials.gov/api/v2/studies/NCT07385937) registry records as their NCT numbers followed by `.json`. Use the [research environment](../requirements.txt) with Poppler pdftocairo 26.01.0. The code verifies the PDF digest and reads square markers relative to the major labeled grid lines. Registry records may change. We checked the plots visually and used the [GENIAL article](https://pmc.ncbi.nlm.nih.gov/articles/PMC9635167/) for the reported analysis choices. Coordinates and derived estimates are our reconstruction under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

```sh
python -B cognition.py "$DATA"
python -B -m unittest test_cognition
```
