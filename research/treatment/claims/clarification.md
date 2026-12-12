# Reproducing the adjusted results and the comparator in Figure 6

Dear authors,

We are using your [Nature Neuroscience study](https://doi.org/10.1038/s41593-026-02472-0) to evaluate how well neuron-based drug rankings transfer to human evidence. Could you help us reconcile two details in the public files?

1. **Which adjusted values define the 12-drug list?** Figure 6b flags all four exposure definitions for the 12 plotted drugs. In the [Figure 6c worksheet](https://static-content.springer.com/esm/art%3A10.1038%2Fs41593-026-02472-0/MediaObjects/41593_2026_2472_MOESM9_ESM.zip), we count 33 of 48 entries below 0.05 in `FDR_MCI`, with four drugs below 0.05 in every model. For example, the trazodone EXP entry is 0.10484586. Could the worksheet use a different multiple-testing adjustment from the analysis in the text? A pointer to the testing family and the adjusted values used for selection would help.
2. **Which analysis population and weights underlie Figure 6d?** The caption gives 59,920. Supplementary Table 14 splits this number between 8,128 taking trazodone and 51,792 in the broader ATC-N06 comparison. The plotted data start with 7,884 and 7,159 at risk for trazodone and escitalopram. We can reproduce the curves and pointwise limits from those risk sets and integer event counts. Are the displayed curves from a different step than the weighted hazard ratio of 0.78? Could you point us to the population flow and balance after weighting for this drug pair?

We would also appreciate guidance on whether the ACE label beside losartan represents a pathway link or a direct pharmacological target. We are keeping these distinct in our analysis.

The [computations](README.md) use public summaries. We do not need any individual records. Thank you for helping us interpret the evidence accurately.
