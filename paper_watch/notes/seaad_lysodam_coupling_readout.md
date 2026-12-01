# SEA-AD lysosome–DAM coupling

The three-fit control-trained generator tracked the full-program readout across 77 donor-region observations (Spearman ρ 0.375–0.417). The Gaussian baseline matched or exceeded it on two of three seeds. The registered pooled GPNMB readout passed its thresholds on one seed. All four iterations are complete.

The original centroid comparison cannot tell whether covariance carries more information than mean expression. Each donor's projected cells were centered and scaled using that donor's own mean and standard deviation. With at most 512 cells, this sets its scored centroid to zero up to rounding. Larger donors were subsampled **after** centering, so their centroid can move through subsampling. The Gaussian drew independent normal coordinates in standardized control PC space. Selected genes used variance across the entire region, and some controls used to fit the reference were scored in the pooled analysis. The V-statistic energy distance also depends on the donor's cell count. A single shuffle per seed provides no calibrated significance test.

A [corrected check on the original SEA-AD regions](lysodam_seaad_donor_design.md) scored 29 unique held-out donors. The donor intervals for the covariance-versus-centroid comparison spanned zero on every completed draw. A [donor-held-out follow-up on public PsychAD microglia](lysodam_psychad_design.md) evaluates centroid and covariance in common, control-fitted program coordinates with equally sized, disjoint samples of each donor's cells.

## SEA-AD design and recorded results

The original question came from a 2026-11-19 preprint on lysosomal response sensing and disease-associated microglial reprogramming. It reported an AD-minus-control difference in lysosome–DAM coupling of +0.072 in SEA-AD. Here each observation is one donor in one of two regions, AnG and LEC, limited to the Immune subclass. The readout correlates two program scores across that donor's cells. The original per-region ParticleGAN used control cells, 30 PCs, and 300 updates per fit. The declared gate required ρ above 0.3 and above Gaussian, centroid, and shuffled arms on every seed.

### Pooled coupling, seeds 0/1/2

| Iteration | Model ρ | Gaussian ρ | Centroid ρ | Shuffled ρ |
|---|---|---|---|---|
| 1, single fit | .255 / .341 / .400 | .432 / .403 / .400 | .030 / .030 / .030 | .014 / .057 / −.063 |
| 2, three-fit mean | .401 / .417 / .375 | .432 / .403 / .400 | .030 / .030 / .030 | .093 / .035 / −.167 |

The reference subtracted the mean control coupling in each region. The observed AD-minus-control difference was +0.046. Its sign agrees with the source estimate. Both analyses used SEA-AD.

### Iteration 3, AD-only associations

Coupling was centered on each region's AD mean. The GPNMB column used raw AD-only coupling as an exploratory measure. Only regions with at least ten qualifying AD donors and ten qualifying controls entered the split analysis.

| Seed | AD−CTRL coupling | Original shuffle 95th percentile of absolute difference | Model ρ | Gaussian ρ | Centroid ρ | Shuffled ρ | Raw GPNMB ρ |
|---|---:|---:|---:|---:|---:|---:|---:|
| 0 | +.049 | .059 | .279 | .303 | .140 | −.115 | .546 |
| 1 | +.049 | .064 | .240 | .364 | .139 | .008 | .510 |
| 2 | +.049 | .064 | .291 | .288 | .139 | .293 | .513 |

The model missed the 0.3 threshold in all three runs across 39 AD donor-region observations. The original null shuffled individual donor-region observations, which can separate repeated measurements of one donor. Its thresholds do not establish donor-level uncertainty.

### Iteration 4, registered pooled GPNMB estimand

The Nov 26 declaration substituted GPNMB for the DAM module, pooled donors and subtracted the regional control mean. It retained the original three-fit ensemble and thresholds.

| Seed | Model ρ | Gaussian ρ | Centroid ρ | Shuffled ρ | All thresholds passed |
|---|---:|---:|---:|---:|---|
| 0 | .152 | .179 | −.039 | .007 | No |
| 1 | .375 | .172 | −.039 | .159 | Yes |
| 2 | .046 | .127 | −.039 | −.051 | No |

The pooled GPNMB outcome varied across seeds and failed the registered gate. Iteration 3 used another population and centering rule, so its exploratory GPNMB correlations answer a different question.

To replay the historical gates with both SEA-AD region files, their annotations, and the paper-watch research dependencies installed, run from the repository root:

```sh
PYTHONPATH=paper_watch ALZ_RUN_LYSODAM_SEAAD=1 python -m pytest -q paper_watch/tests/test_seaad_lysodam_coupling_readout.py
```

A failed scientific gate produces a failed test in this explicit run. The default suite tests the corrected reference geometry on synthetic inputs.
