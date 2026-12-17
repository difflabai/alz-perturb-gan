# What did two drugs do in human nerve cells?

**Neither result is strong enough to move a medicine up the list.** We found direct gene measurements for bumetanide and sildenafil in human neurons grown in a lab. Even the lowest levels tested were far above the earlier estimates of free drug in blood. We do not know the active concentrations in the brain.

![The lowest tested levels were about 12,150 times the estimated free blood peak for bumetanide and about 160 times for sildenafil. Neither comparison establishes brain exposure.](../../../docs/tissue-check.svg)

[Check the measurements](results.csv) · [Sample counts and levels](design.csv) · [Back to the search](https://difflabai.github.io/alz-perturb-gan/#tissue-check)

## Bumetanide

The [study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE182761) recorded gene activity in human neurons derived from stem cells with the APOE4/4 genotype. We compared three cultures exposed to bumetanide with three given the same liquid without the drug. Three untreated cultures gave a separate reference. These are culture counts. We cannot count them as independent donors.

* At six hours, the response across 936 genes was close to unrelated to the difference between neurons from people with and without Alzheimer’s disease. The measured score gave −0.017. ParticleGAN gave −0.036. Positive would mean movement toward the comparison group. The measured score was −0.003 using the untreated cultures.
* We compared the response to [three plates](transfer.csv) of neural precursor cells exposed to bumetanide at the same level. The agreement across 961 genes was −0.010. The precursor study measured at 24 hours and the neuron study at six. We cannot use one to supply the missing result in the other.
* The tested concentration was 10 µM, about **12,150 times** our [earlier unbound blood estimate](../parent_levels/current.csv) of 0.000823 µM. A peak in blood is an imperfect reference for exposure in brain cells.

## Sildenafil

The [series description](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE254742) describes one male donor with familial Alzheimer’s disease and highlights 100 µM. The sample records label the genotype WT and list five levels in each of two sets. We used all five against the matching solvent control at day five. We cannot resolve the genotype discrepancy from these files.

| Tested level in µM | First set | Second set | Together | Together after dropping the leading gene |
|---:|---:|---:|---:|---:|
| 10 | −0.003 | +0.009 | +0.003 | −0.016 |
| 25 | −0.025 | −0.003 | −0.015 | +0.003 |
| 50 | −0.012 | +0.008 | −0.002 | −0.018 |
| 75 | +0.009 | +0.018 | +0.014 | −0.003 |
| 100 | +0.002 | +0.019 | +0.012 | −0.008 |

Scores run from −1 to +1. We combined gene changes before scoring. Removing the gene contributing most to the score flipped the sign at four of five levels. The lowest concentration was about **160 times** the [earlier unbound blood estimate for the same drug](https://github.com/difflabai/osteoporosis-perturb-gan/blob/6ffdbc7250b433eecc4ec92d36edbc7a52894a71/research/treatment/parent_levels/current.csv) of 0.062696 µM. We borrowed only the estimate for the drug.

## What would change the decision?

We need an effect at credible brain exposure that holds across different donors and preserves the structure and function of living nerve cells. These data cannot show whether a person would retain memory or everyday independence. We keep all earlier decisions, including missing results, unchanged.

[Original comparison](../repurpose/PROTOCOL.md) · [Frozen rules](PLAN.md) · [Check the analysis](REPLAY.md)
