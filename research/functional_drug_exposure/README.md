# Dipyridamole and neuronal preservation in Alzheimer’s disease

**Hold systemic dipyridamole as an Alzheimer’s candidate.** Its favorable 0.59 µM nominal neurite-area EC50 in one familial Alzheimer’s cell line was 15 times the estimated 0.039 µM unbound peak for the labeled oral extended-release combination. The model would have estimated 1.27 µM free and placed this comparison on the opposite side of the cellular benchmark. Human unbound brain exposure and the unbound concentration in the culture medium remain unmeasured here. [Exposure calculations](exposure.csv) · [FDA pharmacokinetics, section 12.3](https://www.accessdata.fda.gov/drugsatfda_docs/label/2019/020884s039lbledt.pdf)

Independent binding data leave dipyridamole's free brain exposure unresolved. The referenced stroke trial also supplies an active-comparator cognitive outcome. [Independent experiments and culture-medium analysis](medium/README.md)

A preprint studied cortical neurons from a donor carrying PSEN1 A246E and an isogenic control. The results and Table S2 place drug addition on day 10, while the imaging methods specify day 8. The authors reported improved mitochondrial measurements and limited survival benefit in the Alzheimer’s neurons. Supplementary Table S2 gives neurite cumulative-area EC50 values of 0.69, 0.59, 0.89 and 1.3 µM on days 24, 26, 28 and 30. Untreated cultures were deteriorating by day 22 and reached the floor by day 26. These late estimates describe a particular assay and time point. They do not establish recovered electrical function or preserved memory. In the separate 2 µM Kondo screen, the relative Aβ42, Aβ42/40 and survival readouts were 0.914, 1.046 and 0.940. The compound missed the joint hit criterion. [Preprint and Figure 5](https://pmc.ncbi.nlm.nih.gov/articles/PMC13174590/) · [Supplementary Table S2, page 20](https://pmc-oa-opendata.s3.amazonaws.com/PMC13174590.1/media-1.pdf#page=20) · [Kondo measurements](../../paper_watch/drug_screen/amyloid/parent_results.csv)

The combination label reports total dipyridamole of 1.98 µg/mL at steady-state peak, 0.53 µg/mL at trough and about 99% plasma protein binding. At the upper reported peak of 3.99 µg/mL, the 0.59 µM benchmark still exceeds calculated free plasma by 7.5-fold. The label describes little brain penetration in animals and a bleeding risk for the aspirin-containing product. The evidence that would change the decision is a measured free brain exposure supporting a replicated neuronal function effect across independent Alzheimer’s donors at that exposure. [FDA label](https://www.accessdata.fda.gov/drugsatfda_docs/label/2019/020884s039lbledt.pdf) · [Parent structure and mass](https://pubchem.ncbi.nlm.nih.gov/compound/3108)

## Reading the concentration table

Total circulating µM equals 1,000 times µg/mL divided by active-parent molecular weight. Estimated free circulating concentration is total times the measured unbound fraction. Dividing the nominal assay concentration by that result gives a conditional ratio. To compare free concentrations, multiply this ratio by the unknown unbound fraction in the assay medium and divide by the unknown tissue-to-plasma unbound concentration ratio. Peaks and troughs are snapshots, while the cells experienced drug over time. A ratio alone cannot establish a safe dose, clinical efficacy or the absence of an effect. [Circulating inputs](circulating.csv) · [Cell inputs](cell_assay.csv) · [Calculated ratios](exposure.csv)

## Binding benchmark

The primary ParticleGAN predicted the unbound fraction within a factor of two for 100 of 288 held-out compounds (34.7%). A random forest did so for 123 (42.7%). The primary model's mean absolute log10 error with equal weight per scaffold was 0.486, versus 0.446 for the forest. The paired difference was +0.040 (95% whole-scaffold bootstrap interval +0.010 to +0.070). Fingerprint neighbors scored 0.569. The primary model covered every compound in 172 of 190 test scaffolds with its nominal 90% intervals. Its median interval spanned a 128-fold ratio between endpoints. Only 21 of 103 highly bound compounds were within a factor of two. The current primary and challenger produced identical forecasts within each seed at the saved precision. Treat these as one result. Direct binding measurements remain necessary for prioritization. [All six methods](performance.csv) · [Subset results](subsets.csv)

The split used 986 training compounds on 643 scaffolds, 340 calibration compounds on 199 scaffolds and 288 test compounds on 190 scaffolds. The study fixed the splitting, fitting and advancement rules before scoring. The assay contains active dabigatran in the test partition. Its measured fraction unbound was 0.5288. The separate clinical source reports 0.65–0.66. The other two case parents were absent from the assay. Clinical measurements for the three cases were known at study design. These comparisons cannot establish prospective case selection or experimental replication. The test partition contained no observations at the assay ceiling. [Frozen protocol](PROTOCOL.md) · [Assay description](https://www.ebi.ac.uk/chembl/explore/assay/CHEMBL3301365) · [AstraZeneca source records](https://doi.org/10.6019/CHEMBL3301361) · [Case forecasts](case_estimates.csv)

## Reproduction

Use Python 3.11 with ParticleGAN 0.16.2, torch 2.14.1, RDKit 2024.09.6, NumPy 1.26.4, SciPy 1.16.0, pandas 1.5.3 and scikit-learn 1.4.2. Run these commands from this directory. Preparation verifies the downloaded table by SHA-256. Fitting verifies the installed ParticleGAN sources against the published wheel and the ALZ formulation by SHA-256. Each replay checks committed forecasts and tables. Both seeds use the shared ALZ conditional harness on one joint population, with 3,000 updates. [ALZ formulation](../replication_priorities/inputs/formulation.json) · [PyPI release](https://pypi.org/project/particlegan/0.16.2/) · [Source data](https://dataverse.harvard.edu/api/access/datafile/6413140)

```sh
python compounds.py /tmp/ppbr-replay
python models.py /tmp/ppbr-replay comparators
for variant in primary challenger; do
    for seed in 22 251; do
        python models.py /tmp/ppbr-replay "$variant" --seed "$seed" --check-pypi
    done
done
python score.py /tmp/ppbr-replay
python exposure.py --verify-models case_estimates.csv
```
