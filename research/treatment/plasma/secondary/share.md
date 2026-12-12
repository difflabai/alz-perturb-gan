# A question about the CNR1 assays in Supplementary Data 1

**Draft for the corresponding author of [Sutherland et al.](https://doi.org/10.1038/s41467-023-40064-9)**

Thank you for releasing the secondary pharmacology data. While checking the losartan and glipizide observations we noticed a pattern across the CNR1 records. Could you help us interpret the comparison?

Matching preferred entries by full InChIKey, we found 120 compounds tested in both binding formats. Seven had AC50 values at or below 1 µM in assay 15916. All seven had results above 10 µM in assay 3235. Five of the seven also had both functional measurements, all above 30 µM.

![Paired CNR1 values and lower bounds](cnr1.png)

For losartan, row ID 583647 reports 0.0012 µM with one of two curves used in the summary. Row ID 583697 gives >10 µM. The two calcium assays, 5469 and 5470, give >30 µM. We understand the protocols differ and that a qualified lower bound is not a point estimate.

Can you confirm the assay identifiers, concentration units and handling of the two curves for 583647? If the entries are correct, are there differences in the binding conditions or independent measurements that help explain the split? A check on those specific records would help us decide whether to include this activity in a target model.

[Reproduction and limitations](README.md) · [Seven matched compounds](displacement.csv) · [Losartan and glipizide source rows](source_controls.csv)
