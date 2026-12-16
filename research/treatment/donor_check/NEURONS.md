# Does the vorinostat pattern hold in a different type of neuron?

16 December 2026. Follow-up selected **after** seeing the main donor results. This is a new test on public data. We know which way the earlier readings went and the study metadata, gene overlap and reported concentrations below. We have not scored the new expression matrix. Keep it separate from our original screen. No study group here represents people with Alzheimer’s disease.

## Why check this?

In the [six-hour experiment](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE119291), the drug name links to 1 µM in neural progenitor cells. The change pointed away from our measured gene pattern in all 24 lines, across eight plates, but just four cleared the earlier cutoff. The wells for a given drug occupy the same relative positions. Comparing with a nearby vehicle still gives the same direction in all 24 lines. ParticleGAN’s direction gave fewer positive signs and no scores above the cutoff. A single concentration and fixed plate positions leave us uncertain.

## Test in GSE115205

Use [the independent neuronal experiment](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE115205), the normalized matrix and the matching sample sheet. The archive reports several days of exposure. It includes two iPSC-derived neuronal lines, one control and one from a person carrying the A152T tau variant. There are 36 measurements but only two source lines. Match to the vehicle in the same line and culture batch. Keep all four pairs in each line at 0.5 and 1 µM and all five at 2.5 µM.

1. Use the normalized log2 FPKM values as released, without another logarithm. Restrict to unique Ensembl IDs overlapping the same LINCS landmarks and the [two fixed directions](../repurpose/contrasts.csv.gz). Count shared genes and require at least 800. Use the same negative Pearson correlation, the original direct cutoff and the existing ParticleGAN direction. Include all usable pairs. A missing control invalidates its own comparison.
2. Primary question at **1 µM**, the matching level. Does the direction hold in every paired culture of both lines? Does it clear the direct cutoff every time? Also report the median per line, how many paired cultures would pass with the generated direction, and the result from averaging each line’s changes before scoring. As a sensitivity check repeat with ranks instead of values. Keep the other two concentrations separate. No dose selection from the outcome.
3. Report how all three concentrations compare to both earlier blood estimates, [measured drug in cerebrospinal fluid](https://pubmed.ncbi.nlm.nih.gov/32493453/) from a separate setting, the [other cell test](https://pmc.ncbi.nlm.nih.gov/articles/PMC5894944/) and the [clinical trial record](https://clinicaltrials.gov/study/NCT03056495). This can reduce our confidence in a signal or justify a better laboratory comparison. Neither gene activity nor these levels can show that the drug preserves memory or daily function.
