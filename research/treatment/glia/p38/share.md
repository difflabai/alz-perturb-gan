# Two questions about p38 inhibition

These notes address different compounds and measurements. Each is a draft for a separate research discussion. [Analysis and replay](README.md)

## To an independent human neuronal culture group

**Do achievable concentrations of losmapimod change neuronal function as well as the protein score?**

[Figure](response.png) · [Source study](https://doi.org/10.1016/j.neuron.2024.10.029) · [Donor test](DONORS.md)

We identified losmapimod in [a screen for preserving neurons alongside glia](../README.md). In an independent 3D culture dataset we projected protein measurements onto a gene expression difference between older Alzheimer’s and control donors. Three treated cultures all scored below three untreated disease cultures. With two normalization methods the difference to controls was about 84% smaller on that one score. The same result held directionally after removing tau and HSPB1.

This is a small projection on an exploratory, cross-modality score. Across the whole protein profile, one normalization gave a smaller distance to controls and the other a larger one. Only one treated control was available. The direct RNA comparison outperformed the trained generators.

Would an independent dataset with measured free drug and a functional endpoint let us test the direction at human-relevant exposure? In particular, the published 20 µM figure concentration is about 68 times the highest mean **total plasma peak** in [one human study](https://doi.org/10.1111/bcp.14884). We have no evidence that the neuronal effect occurs at tolerable brain concentrations.

## To the early neflamapimod pharmacology study team

**Can you confirm the exposure and CSF collection time points in Figure 2?**

[Figure](cytokines.png) · [Source study](https://doi.org/10.3390/cells15191803) · [Dose analysis](CLINICAL.md)

We reanalyzed the seven plotted observations per marker. With the plotted trough alone, a decreasing monotone model reduced leave-one-out squared error by 82% for CSF IL-8 and 59% for IL-6 versus predicting the training mean. For IL-8 the gain persisted when we removed any one observation and repeated the analysis. For IL-6 the gain disappeared when we removed either of the two lowest exposures. A second model based on reported blood-cell potency showed the same distinction. Our joint two-marker criterion failed.

The axes and results refer to day 41, the caption mentions day 42, and the participant description mentions complete sampling on day 40. Could you confirm which trough and collection window correspond to the seven plotted changes? Would the IL-8 result hold with an absolute-change outcome or adjustment for baseline? Aggregate confirmation would be sufficient.

We would treat this as a question about a pharmacodynamic marker. The study was uncontrolled and the separate [randomized trial](https://doi.org/10.1186/s13195-021-00843-2) missed its episodic-memory endpoint.
