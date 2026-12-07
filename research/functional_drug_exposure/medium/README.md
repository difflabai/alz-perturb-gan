# Does serum binding change the dipyridamole decision?

**Keep systemic dipyridamole on hold.** An independent experiment measured 1.9–3.5% free dipyridamole in human plasma at total concentrations of 2–10 µM and 75–100% free in medium with 10% fetal calf serum at 0.08–5 µM. Applying those ranges to the reported 3.92 µM human peak and 0.59 µM nominal neurite-area EC50 gives a required free brain-to-plasma ratio of **3.22–7.91**. Using the label's approximate 1% free plasma fraction gives 11.28–15.04. These are sensitivity ranges across source values. The independent experiment used an analogue of the culture medium. The cited cortical-neuron protocol actually used supplemented Neurobasal Plus, including B-27 Plus and CultureOne, without listed added calf serum. Its drug-specific free fraction remains unknown. At equal free brain and plasma concentrations, that fraction would need to be at most 0.126–0.233 at the central peak using the independently measured plasma range. [Paired binding study](https://pubmed.ncbi.nlm.nih.gov/2045716/) · [Cortical neuron methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC12168126/) · [Required ratios](required_partition.csv)

The preprint's results and supplementary Table S2 describe drug addition on day 10 for the PSEN1 neurite experiment. Its imaging methods say day 8. The source leaves the timing unresolved. The late neurite response comes from one familial Alzheimer’s donor and an isogenic comparator. A matched free-concentration measurement in the neuronal medium and evidence that the free concentration reaches brain tissue would make a functional replication interpretable. [Preprint, Figure 5 and imaging methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13174590/) · [Separate source and model calculations](model_sensitivity.csv)

PRoFESS directly measured cognition in people who had experienced ischemic stroke. With aspirin/extended-release dipyridamole, 426/8,607 assessed participants (4.95%) were judged to have dementia at the penultimate visit, compared with 391/8,663 (4.51%) assigned clopidogrel. The investigators reported p=0.18. A decline of at least three MMSE points occurred in 764/7,427 versus 863/7,622, with reported RR 0.91 (95% CI 0.83–1.00). These were separate assessed subsets. The trial compared two secondary stroke-prevention regimens and cannot isolate dipyridamole's effect in established Alzheimer’s. [Randomized trial and Tables 5–6](https://pmc.ncbi.nlm.nih.gov/articles/PMC2772657/) · [Transcribed outcomes](profess.csv)

## External test of free drug in culture medium

On 62 measurements from 33 compounds in five serum-containing conditions, ParticleGAN plus an albumin dilution calculation reached 82.6% within a factor of two, with equal weight per compound. Ridge reached 84.1%, the random forest 78.0% and the assumption that all nominal drug was free 72.7%. Using ParticleGAN's plasma value directly gave 15.2%. Each of the 27 test scaffolds was excluded from model fitting. Measurements in different media on the same drug remain linked. [Predictions and observations](medium_results.csv) · [Full performance table](performance.csv)

| Method | Compound-weighted mean absolute log10 error | Within twofold |
| --- | ---: | ---: |
| Ridge with dilution | 0.1668 | 84.1% |
| ParticleGAN with dilution | 0.1673 | 82.6% |
| Forest with dilution | 0.1911 | 78.0% |
| Always free | 0.2593 | 72.7% |
| Published Armitage mass-balance model | 0.2816 | 71.2% |

The primary model met the frozen rule on the full serum-containing panel. The paired error difference against the forest was −0.0238 log10 (95% scaffold-bootstrap interval −0.0498 to −0.00018). After excluding rows at the published censoring midpoints, the interval crossed zero (−0.0513 to +0.0017). The primary and challenger gave the same forecasts at the stored precision. Ridge performed comparably. For 19 drugs in a serum-free medium, the dilution equation predicted 100% free for every drug and achieved 68.4% within twofold. Among nine serum-containing observations for five drugs with measured free-to-nominal ratios at or below 0.25, ParticleGAN overestimated every ratio by more than twofold. That last subgroup is exploratory and selected by measured outcome. These results support prioritizing direct measurements, especially for strongly bound drugs. They do not validate predicting tissue exposure. [Prespecified tests](PROTOCOL.md) · [Performance by medium and subset](performance.csv)

The external observations came from the published comparison's supplement, Tables S1, S2 and S4. They include cell-free drug measurements in cardiomyocyte maintenance medium, measurements in two cell-based bioassays, and three drug-only media used for HepG2, HepRG and MCF7 studies. Binding, adsorption, nominal recovery, exposure time and concentrations can differ across experiments. The albumin calculation assumes linear nonsaturating binding, comparable affinity and reference albumin concentrations of 338 µM in bovine serum and 600 µM in human plasma. It cannot represent all of those differences. [Comparative study and supplementary archive](https://pmc.ncbi.nlm.nih.gov/articles/PMC12196727/) · [Drug study](https://doi.org/10.1002/cpt.1259) · [Two cell-based assays](https://doi.org/10.1021/acs.chemrestox.0c00067) · [Three measured media](https://doi.org/10.1016/j.tox.2024.153826) · [Binding assumptions](https://doi.org/10.1111/cts.13616)

## Reproduction

Use the environment for the parent study and openpyxl to read the published workbook. Run the commands from this directory. The archive checksum, compound list and ALZ settings are fixed. Excluding external scaffolds reduced the original 986 training parents to 950 on 631 scaffolds. The 33 external drugs and three clinical cases contribute no training or calibration outcomes. The measured-plasma comparator looks up independent plasma measurements by exact normalized parent for 18 of the 33 drugs. The two ParticleGAN settings use ALZ `unified_v17` from the 0.16.2 release, with both seeds. The protocol and individual forecasts were each committed before the numerical assay outcomes were opened. All four fits were replayed. [Formulation](../../replication_priorities/inputs/formulation.json) · [Original binding benchmark](../README.md#binding-benchmark) · [Frozen study panel](panel.csv)

```sh
python ../compounds.py /tmp/ppbr-replay
python dataset.py /tmp/medium-replay
python forecast.py /tmp/ppbr-replay /tmp/medium-replay comparators
for variant in primary challenger; do
    for seed in 22 251; do
        python forecast.py /tmp/ppbr-replay /tmp/medium-replay "$variant" --seed "$seed" --check-pypi
    done
done
python dataset.py /tmp/medium-replay --outcomes
python evaluate.py /tmp/ppbr-replay /tmp/medium-replay
python translate.py --verify-models predicted_plasma.csv
```
