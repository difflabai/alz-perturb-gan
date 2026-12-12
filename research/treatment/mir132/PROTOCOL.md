# Does the tau model pick up a second signal in human neurons?

**12 December 2026, before reading per-drug miR-132 measurements.** Test whether the existing structure model enriches for an independent neuronal RNA response, and identify candidates with both measured responses. An RNA change alone cannot establish a useful treatment. Direct electrical, synaptic and toxicity measurements take priority in any disagreement.

## Question and limits

Use the [human induced-neuron study](https://www.nature.com/articles/s41467-023-43293-0) and [GSE216991](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE216991). The study tested compounds at nominal 10 µM and sampled after 24 hours. This is a different dose, cell line, time point and endpoint from the [tau and ATP assay](../../../paper_watch/drug_screen/PROTOCOL.md) at nominal 5 µM. In particular, a saracatinib measurement here cannot resolve the 2–5 nM question. One well per treatment gives no biological replication. Missing and quality-filtered treatments carry no inference of safety. This is retrospective. Known results include the positive control forskolin, the named cardiac glycosides and BIX02188. We have inspected metadata, titles, sheet headers and batch counts.

Use the common exact library codes in the GEO raw workbook and the post-ComBat supplementary table. Track missing rows, including the discrepancy between 46 DMSO entries in GEO and 42 reported in the paper. Use only controls also available in the processed table for the main analysis. Verify the raw-count denominator against the supplied total. Use counts per million of hsa-miR-132-3p, divided by the corresponding within-batch DMSO median. The prespecified signal requires at least 1.5 times that median **and** a value above every DMSO well in its batch. This is a prioritization convention. It does not control a false discovery rate across the screen. Report the continuous fold, batch-adjusted percentile in the published data and all-DMSO sensitivity. Inspect the positive controls first. If fewer than half of forskolin wells clear this threshold, stop any claim of useful classification.

## Choices before opening the readout

Map each non-control name to a single PubChem record using the submitted term in the registry. Verify the full InChIKey with RDKit and apply the existing tau screen salt-removal and uncharging function. Exclude unresolved structures, duplicate connectivities and the prior examples digoxin, ouabain, digitoxin, oleandrin, proscillaridin, lanatoside, deslanoside and BIX02188 from the primary comparison. Name-based assignments are provisional. Inspect the selected mappings and report sensitivity to known compounds. Record all exclusions.

Use the [saved networks](../../../paper_watch/drug_screen/results/network.npz) to predict the original tau and ATP margin on the screen chemicals whose parent connectivities did not occur in model fitting. Compare the top ten distinct compounds with the following alternatives, using the same candidate universe, descending score and ties by library code.

1. Maximum Tanimoto similarity to a measured repeat tau and ATP hit, a direct chemical precedent.
2. Five-neighbor mean of the measured worst-replicate joint margin.
3. A ridge model (penalty 1) on the same 2,048-bit Morgan fingerprint as the network, predicting worst tau and worst ATP separately, then using the smaller margin to the two thresholds.

Give the frozen list, actual number of signals, average log2 fold change and the random expectation over eligible compounds. Estimate one-sided random-selection probabilities conditional on the selected numbers per batch. Compare the network with each alternative by swapping batch-adjusted outcomes of discordant compound picks, preserving shared picks and using an exact paired test on the binary endpoint. Use a fixed pairing by rank after removing overlap. A network win needs at least three signals, a larger count than each comparator and one-sided p ≤ 0.05 against each after Holm adjustment. Report associations across the entire eligible list and uncertainty by chemical-group resampling. No retuning on outcomes. Missing outcomes are counted separately and earn no success.

## Independent checks

For exact overlaps with the earlier tau assay, use its archived family-held-out network margins, five-neighbor scores where available and measured worst-replicate margin to rank ten compounds per method. Use the held-out ridge and neighbor comparators as archived. Separately tabulate all measured tau hits that also pass the RNA threshold. Check measured amyloid and cell counts on exact matches, excluding changed identities from the original assay unless confirmed in the reanalysis. Check [neurite injury](../../../paper_watch/drug_screen/neuronal_tolerance/README.md) where a match exists. A compound passing the biomarker screen still needs measured function and a tolerable, realistic exposure. Name the active form and the next observation required to distinguish a lead from assay stress.

Push the registry and exact choices before scoring. Report all results including failed controls, the original reference drugs and negative comparisons.
