# What does plasma efavirenz tell us about exposure in the brain?

**Keep efavirenz on the experimental list.** Plasma predicted the concentration of the parent drug in cerebrospinal fluid (CSF) reasonably well in one cohort. Using a high plasma concentration to select people for metabolite testing, however, would have missed 12 of the 14 people above the laboratory comparison value. For the Alzheimer’s work, the next decision depends on measuring unbound parent drug and 8-hydroxyefavirenz at the doses under study, then testing whether those paired exposures preserve neuronal structure and activity across independent donors. [Existing lead and clinical prediction](../../paper_watch/functional_rescue/EFAVIRENZ.md) · [Paired human measurements](https://doi.org/10.1093/jac/dky481)

## How accurately did plasma predict CSF?

The Cape Town study measured 47 adults receiving efavirenz for another indication. From Figure 1c we recovered 34 distinct centers of 46 quantifiable parent-drug pairs. Overlapping points obscure the rest. The squared correlation in log concentrations was 0.921, close to the published 0.91. In panel d all 17 quantifiable metabolite pairs were visible. Their association with plasma parent was negative (R² 0.241, published 0.24). The other 30 people had CSF metabolite below 3.125 ng/mL. Predictions for the 17 therefore describe a selected group. The two panels come from the same cohort. [Original figure and assays](https://doi.org/10.1093/jac/dky481) · [Digitized coordinates](points.json)

The table reports the geometric mean factor by which a held-out CSF prediction differed from its measurement. A factor of 1 means exact agreement. Each visible observation was held out once across five folds. Fold IDs came from hashing plotted coordinates under the frozen protocol. Centering, scaling, model fitting and calibration used only the training observations in each fold. Both ALZ model settings gave the same forecasts. [Protocol](PROTOCOL.md) · [Predictions](predictions.json) · [Scores](results.json)

| Forecast using plasma parent | Parent CSF, 34 pairs | Metabolite CSF, 17 quantifiable pairs |
| --- | ---: | ---: |
| Training CSF median | 2.11× | 1.35× |
| Constant CSF/plasma ratio | 1.26× | 1.89× |
| Log-linear regression | **1.25×** | **1.30×** |
| Local median of observed pairs | 1.40× | 1.33× |
| ParticleGAN, raw draws | 1.99× | 1.35× |
| ParticleGAN, calibrated draws | 1.73× | 1.34× |

Log-linear regression missed by more than a factor of two on 1/34 parent measurements, compared with 10/34 for calibrated ParticleGAN. The model failed the prespecified advancement rule. With the forecasts held fixed, the 12 obscured pairs would have to favor ParticleGAN over regression by an average greater than 0.40 log10 units to reverse their ranking across all 46. Performance after refitting on those missing observations is unknown. In two external reports, at median plasma values of 2,145 and 2,170 ng/mL, median total CSF was 13.9 and 18.8 ng/mL. Regression predicted 14.2 and 14.4, and ParticleGAN predicted 16.7 in both. This checks two study medians. Individual external prediction error remains unknown. [Best et al.](https://doi.org/10.1093/jac/dkq434) · [Avery et al.](https://doi.org/10.1128/AAC.02329-12)

## Who had elevated CSF metabolite?

Fourteen of 47 exceeded 3.3 ng/mL, a comparison derived from injury in cultured rat neurons. Its clinical toxicity threshold is unknown. Twelve of those 14 had plasma parent in the middle band of 1,000 to below 3,000 ng/mL. Two had at least 3,000 ng/mL. None had less than 1,000 ng/mL. All 14 events are identifiable in panel d. Panel a supplies 36 distinct plasma measurements for the full 47-person cohort, leaving 11 unresolved. Allowing all 11 to fall in any one band gives bounds of 40–63% above the comparator in the middle band and 9–17% in the high band. Shifting mark centers by one pixel preserves the 12 and two events and widens the combined bounds to 40–67% and 8–17%. These are bounds on observed sample fractions, conditional on the recovered marks, with no individual matching across panels. [Original concentrations](https://doi.org/10.1093/jac/dky481) · [Laboratory comparator](https://pmc.ncbi.nlm.nih.gov/articles/PMC3500535/)

A separate randomized substudy also found a lower assigned dose could coincide with higher CSF metabolite. At 400 and 600 mg, 11/14 and 7/14 people exceeded 3.3 ng/mL. Geometric mean CSF parent was 16.4 and 19.5 ng/mL, while metabolite was 5.08 and 3.08 ng/mL. Its metabolite assay included hydrolysis. Neither study measured this relationship in people receiving 1–50 mg for Alzheimer’s disease. [Randomized substudy](https://doi.org/10.1093/cid/ciu976)

## Does the neuron result reach a relevant human exposure?

In one human APP-duplication neuronal line, the published mean phosphorylated-to-total tau ratio relative to control was 0.95 at 0.205 µM nominal efavirenz, 0.76 at 5.56 µM and 0.63 at 10.0 µM. In a separate 13-person study, measured unbound CSF parent was 4.12 ng/mL at the median, or 0.0131 µM. For a nominal 10 µM culture exposure to match that free concentration, 0.131% of the drug would have to be unbound in the medium. The experiment did not establish that fraction or exposure at the intracellular target. Autopsy measurements of total brain tissue (regional medians 1,227–4,854 ng/g) likewise cannot supply the missing free neuronal concentration. The measurements support a comparison at measured free exposures. They do not establish neuronal protection or an Alzheimer’s dose. [Neuron Figure 6D](https://pmc.ncbi.nlm.nih.gov/articles/PMC6414424/) · [Six digitized means](neuron.json) · [Free CSF measurements](https://doi.org/10.1128/AAC.02329-12) · [Brain tissue study](https://pmc.ncbi.nlm.nih.gov/articles/PMC6742940/)

## What happened to people with Alzheimer’s?

The five-person pilot reported a 12% and 14% rise in CSF 24-hydroxycholesterol in its two 200 mg completers. Its cognition results contain an unresolved discrepancy. The text describes three-point Montreal Cognitive Assessment gains for both people at 50 mg and declines of three and two points at 200 mg. Figure 1 shows one 50 mg score changing from 20 to 21 and only a baseline score for the person who withdrew with a rash. The 200 mg bars show 17 to 14 and 8 to 7. Placebo stayed at 22. The pilot establishes neither a reliable treatment effect on cognition nor preservation of daily function. The EU 1, 10 and 50 mg dose-finding study listed CSF 24-hydroxycholesterol as its primary endpoint and had no results in its public record on 7 December 2026. [Pilot](https://doi.org/10.1186/s13195-022-01151-z) · [Original Figure 1](https://link.springer.com/article/10.1186/s13195-022-01151-z/figures/1) · [Digitized cognitive scores](pilot_moca.json) · [EU trial registry](https://euclinicaltrials.eu/ctis-public/view/2023-509613-37-01)

## Reproduce

Use the [pinned CPU environment](../replication_priorities/risk_readout/requirements.txt) for training. Each fit checks the published ParticleGAN release, wheel digest and [ALZ formulation](../replication_priorities/inputs/formulation.json). Source extraction also uses OpenCV, SciPy, requests, Beautiful Soup and Poppler. From this directory, these commands verify the archived outputs. The first three accept local source files with `--image` or `--pdf`.

```sh
python -B source.py
python -B neuron.py
python -B pilot.py
for panel in c d; do
  for fold in 0 1 2 3 4; do
    for variant in primary challenger; do
      for seed in 22 251; do
        python -B fit.py "$panel" "$fold" "$variant" "$seed" || exit 1
      done
    done
  done
done
python -B predict.py
python -B score.py
python -B verify.py
```
