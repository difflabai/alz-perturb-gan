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

## Results

**The pooled direction usually repeated, while the full stage profile varied.**
CLEC5A was present in all nine panels. High-minus-Not-AD was positive in 14
of 18 generated profiles and ranged from −0.123 to +0.297 across fits, in
mean per-cell log1p(panel CP10k). Taking each donor's mean first, the
observed pooled expression peaked at Low in every fold panel. Only 7 of 18
generated profiles had that peak. Six peaked at Intermediate, four at High
and one at Not AD. Each fit contributed one generation draw. The pilot
archive came from CPU, while the other 17 came from CUDA.

**The within-subtype contrast remained positive on fold 0's second seed.**
At seed 1 the stage means were 0.565, 0.679, 0.780 and 0.824. High minus
Not AD was +0.259. The eight seed-0 draws previously averaged +0.235.
Seed 1 peaked at High and seed 0 at Intermediate. Both missed the Low peak
in the earlier donor-supported within-subtype reference. All six archived
arrays matched the seed-1 CUDA replay bit for bit over all 37 target
conditions. The replay adds one generation draw for one additional fit,
using the same fold's donors and frozen subtype classifier.

[Per-fit values, input hashes and replay checks](results/confirmation_CLEC5A.json)

## Reproduce

On the research host, create an empty output directory and run from the
code checkout. The retained fits and raw data are read-only inputs.

```bash
PY=/mnt/nvme/ai/conda/anaconda3/bin/python3
DATA=/ml2/alz
OUT=$(mktemp -d)
STUDY=analysis/query_tool_20261120
SCORE=$DATA/runs/coverage_empf_confirm_20261120/scores/fold0/seed1/score.json
ARCHIVE=$DATA/runs/microglia_empf/generated/fold0/seed1/generated_cellshape@0.5:biascal:stagehalf.npz
PYTHONPATH="$DATA/artifacts/native-releases/particlegan-0.10.0/site-packages" \
  "$PY" -B "$STUDY/generate_cells.py" --confirmation-score "$SCORE" --replicate 0 \
  --device cuda --gpu-mem-fraction .04 --check-archive "$ARCHIVE" --out "$OUT/seed1.npz"
"$PY" -B "$STUDY/confirmation_profiles.py" --data-root "$DATA" \
  --replay "$OUT/seed1.npz" --out "$OUT/confirmation_CLEC5A.json"
```

For the pooled comparison alone, omit `--replay`; it only requires the
retained archives, score records, fold caches, NumPy and SciPy on CPU.
