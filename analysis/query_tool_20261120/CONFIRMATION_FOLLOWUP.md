# Exploratory follow-up using completed confirmation fits

The original query used one fit and eight generation draws. Two follow-ups
are possible after the nine-fold, two-seed confirmation. We chose these
comparisons before extracting the gene results on 2026-12-01.

1. For CLEC5A, read the retained default-readout archive for each fit (the CPU
   pilot and 17 CUDA CLI archives). Average bag means within each target donor,
   then give each of the 37 development donor conditions equal weight within
   its stage. Compare the sign of High minus Not AD and the peak stage against
   measured expression computed with the same fold panel and donor weighting.
   Give each fit's result and count how often the direction and peak agree.
   The archives support a pooled-cell comparison. Subtype means cannot be
   recovered from bag means.
2. On fold 0, repeat the original within-subtype CLEC5A calculation on seed 1
   with generation replicate 0. Use the same two classifier-assigned subtypes
   and stagehalf readout. Check the six original arrays bitwise against that
   fit's retained CUDA archive to establish whether this replay measures
   the same draw. Report both the direction and peak, whether or not they agree.

The cohort recurs in each fit. Each fold has its own gene panel. Counts of
positive fits or matching peaks are descriptive. These comparisons cannot
establish a population effect, improve a predictive score, or test a treatment.
