# HypoAD microglia readout

The historical single-fit and ensemble evaluations both fell below the DAM-program
baseline in average donor AUROC. [Recorded results and corrected evaluation](#recorded-cohort-results)

Find: Yu et al., Nature 2026 (doi 10.1038/s41586-026-11305-w),
published 2026-11-18 — the ALZ paper watch's cycle-4 top find.
Route: NEW DISTRIBUTION + READOUT — hypothalamic microglia, a
region/compartment no prior cycle has touched (SEA-AD covers ten
neo-/allocortical regions; the hypothalamus is not among them).

Data: GEO GSE342635 (public on 2026-10-05). Processed series object
GSE342635_HypoAD.h5ad is 51,107,823,722 bytes for 614,403 nuclei;
GEO carries NO per-sample supplementary files, and the only
per-cell-type subset is a neuron-only object (9,322,705,096 bytes).
Raw FASTQs: BioProject PRJNA1330312. Access on 2026-11-18 (iteration
0, below): plain GETs to ftp.ncbi.nlm.nih.gov returned 403 through that
run's proxy while Range requests succeeded, and aiohttp (the fsspec
HTTP backend) did not connect. Access recheck on 2026-11-20 from
pop-os: `curl -I` returns HTTP 200, a range read returns 206 with
`Content-Range: bytes 0-7/51107823722`, and the first bytes are the
HDF5 signature. Access is therefore not the blocker from this host;
at that checkpoint the remaining cost was the transfer of the 51,107,823,722-byte object
(CPU/network only, roughly 1-6 h depending on throughput).

Design: donor is the unit (DREAM-Challenge leakage lesson). Per
seed: fit the unmodified company-standard ParticleGAN (EMPF recipe)
on microglia from a random half of the 7 control donors; score the
held-out control donors and the 6 sporadic-AD donors. The familial
APOE4/4 donor AD_44 (as in the paper) and the young reference donors
are removed before grouping (`alztest.hypoad.EXCLUDE_DONORS`; a
missing AD_44 is an error, not a silent pass). Gene selection (top
1,500 by variance plus the module genes), module-gene z-scoring, PCA
and component standardization are fitted on the fit-control cells
only and applied unchanged to all cells. Readouts: per-donor
energy-distance deviation AUROC (AD vs held-out control), DAM-program
score AUROC (paper's own module genes, DAM minus homeostatic,
per-donor mean), Gaussian and linear-centroid arms,
shuffled-diagnosis arm. Every model AUROC is reported with its donor
counts (fit controls, held-out controls, AD), the exact
label-permutation p over scored donors, and a stratified
donor-bootstrap 95% interval.
Assertions: model permutation p <= 0.05 and bootstrap lower bound
> 0.5 at every seed; mean > shuffled + 0.15; mean > DAM-program-only;
mean > Gaussian. With 3 fit controls, 4 held-out controls and 6 AD
donors there are C(10,6) = 210 label assignments, so AUROC moves in
steps of 1/24 and the smallest attainable p is 1/210. The earlier
"AUROC > 0.65 every seed" rule was dropped: at this donor count it
is not a calibrated bar. The permutation p is the calibrated quantity
(exact, conditional on the fit split). The percentile bootstrap
interval over 4 and 6 donors is coarse and is reported as
descriptive only; requiring its lower bound above 0.5 at every seed
is close to requiring near-perfect separation, so it is a strict
gate, not a calibrated one.

Known structural limit, stated before any run: 13 usable donors is
the whole cohort. Every prior closed loop in this watch (SEA-AD
ordering, LL burden, resilience) was ultimately donor-bound; this
one starts there. A weak-but-stable signal is the realistic best
case at toy scale, and a donor-bound partial is an acceptable,
honest outcome — what would change the verdict is a larger
hypothalamic cohort, which does not exist yet.

## Iteration log

- Iteration 0 (access) — RESULT: data verified open, extraction
  seam found, bulk transfer is the binding constraint.
  GEO series verified live (public 2026-10-05; supplementary files
  enumerated; sizes probed by Content-Range: full object
  51,107,823,722 B, neuron-only 9,322,705,096 B, RDS 11.3 GB).
  Three extraction routes tried on 2026-11-18:
  (1) fsspec/aiohttp HTTP random access — aiohttp does not connect
  through this environment's proxy at all (connection timeout);
  (2) requests-based range-caching file object (scripts/rangefile.py)
  + anndata backed read — opened the file and began reading, then
  died on a proxy-dropped block while reading layers/counts;
  retries patched in, but an h5py metadata walk of the 51 GB object
  over range requests proved too slow to complete in the run
  (>200 s without finishing the X group header walk);
  (3) chunked ranged download (plain GETs 403 on this proxy; range
  GETs succeed) — sustained ~3.5 MB/s aggregate even with 8 parallel
  streams, so the 9.3 GB neuron object (the structure-learning
  subset; same annotation table) is a ~45-minute pull and the full
  object ~4 hours at that rate. The neuron download was left
  running in the background of the watch's local repo
  (scripts/parallel_download.py, resumable by part files).
  Status: test implemented and skipping cleanly with the precise
  DataUnavailable reason; iteration 1 (first fit) waits on the
  bulk transfer landing. This is an access-format finding, not a
  data-availability blocker: the data are public, the packaging
  (one 51 GB object, no per-sample files) is what gates toy-scale
  use. Next cycle: check the neuron download, learn the obs map
  from it, extract microglia row-slices from the full object with
  the same ranged tooling (or finish the full download), run
  iteration 1.
- Review fixes (2026-11-20, before any fit). (1) AD_44 was excluded
  only in the text: the code removed young donors and left AD_44 in
  the AD group. It is now removed before grouping. (2) Gene variance,
  PCA and the PCA standardization were computed on all cells,
  including the held-out control and AD cells being scored; they are
  now fitted on fit-control cells only (a unit test perturbs held-out
  cells and checks the fitted basis is unchanged). (3)
  scripts/extract_hypoad_microglia.py printed obs and wrote an obs
  parquet; it now reads a local copy of the GEO object and writes
  data/hypoad_microglia.h5ad with the microglia rows, raw counts and
  donor/condition/cell_type, with paths resolved from the script
  location. (4) parallel_download.py now runs curl with --fail and
  --retry and deletes failed parts, so an HTTP error body cannot be
  kept as data; RangeFile raises a clear error without a 206 and a
  Content-Range total. (5) The 2026-11-18 neuron transfer is not
  assumed to exist: the 2026-11-20 review found no partial HypoAD
  file on /ml2, /mnt/nvme, /home or /tmp.
  Status: no fit has been run. Next step, separate from this code
  change: download GSE342635_HypoAD.h5ad into a gitignored data
  directory with more than 60 GB free, extract microglia, run
  iteration 1 and record the numbers here.
- Second review pass (2026-11-20, before any fit). (1)
  parallel_download.py keeps a request's bytes only when the final
  response is 206 with a Content-Range that starts at the requested
  offset and names the expected total, and caps each request with
  --max-filesize, so a server that answers a range request with the
  full 51 GB body is cut off instead of filling the disk. (2) The
  per-part 3600 s wall-clock timeout, which would have killed every
  attempt below about 0.9 MB/s per connection, is replaced by curl
  stall detection (below 10 kB/s for 5 min); a stopped part resumes
  from the bytes it holds instead of restarting. (3) The extractor
  drops microglia-pattern labels that also name macrophages,
  perivascular or border-associated cells or monocytes (for example
  'Micro-PVM'), reads raw/X when there is no counts layer, and refuses
  a matrix that is not integer counts. uns['hypoad_extract'] records
  the labels kept and excluded and the cells per raw condition label;
  copy these into this log on the first real extraction. (4) HC, NC,
  healthy and normal are now read as controls, and the readout stops
  with the donor counts per raw condition label when fewer than 3
  control or 2 AD donors remain. Still no fit has been run.
## Recorded cohort results

The 51,107,823,722-byte GEO file yielded 55,765 microglia. The reported
analysis used 48,591 cells from 13 donors after removing three young donors
and the familial case. In the release the familial donor is `AD7` and its
condition is `AD_44`. Each split used three controls for fitting and scored
the other four controls and all six sporadic AD donors.

| Seed | Single fit | Three-fit ensemble | Gaussian | Centroid | DAM program | Shuffled (single) |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.667 | 0.667 | 0.583 | 0.583 | 0.625 | 0.125 |
| 1 | 0.625 | 0.583 | 0.625 | 0.625 | 0.667 | 0.417 |
| 2 | 0.583 | 0.542 | 0.500 | 0.500 | 0.708 | 0.458 |

The three-fit ensemble moved one of 24 case–control pairs in the wrong
direction on each of splits 1 and 2. Both single-fit and ensemble means
fell below the DAM-program mean. The six cases recur in every split, so
the three AUROCs describe sensitivity to the control split and training
seed. The experiment ended after the ensemble. [Single-fit report](https://github.com/difflabai/alz-perturb-gan/pull/17#issuecomment-7228982353), [ensemble report](https://github.com/difflabai/alz-perturb-gan/pull/17#issuecomment-7293061562)

### Exact rank resolution

With four scored controls and six cases there are 210 assignments of six case
labels. In the absence of ties, the reported DAM scores correspond to 15, 16,
and 17 correctly ordered pairs out of 24. Enumerating the 210 assignments gives
one-sided tail probabilities of 64/210 (0.305), 50/210 (0.238) and 37/210
(0.176), respectively. Even 20/24 correctly ordered pairs gives 12/210
(0.057). At least 21/24 (AUROC 0.875) is needed to clear 0.05. This reconstruction
assumes exchangeable scored donors and distinct scores. The aggregate table
cannot establish whether there were ties, recover donor-bootstrap intervals,
or test the paired difference between DAM and the model.

### Corrected evaluation

The historical driver in commit `e557e8a` selected variable genes on all
eligible cells before the donor split. Its five-array return matches the
older readout in `f547804`, which also fitted PCA on all cells. The reviewed
readout expects six inputs. Thus the published table records exploratory
outcomes from the historical workflow. A score receipt from the corrected
design is still needed for a held-out performance claim.

The driver now uses the same preparation path as the tests. The familial
case is excluded when its marker appears in the donor or condition field.
Each split chooses genes, learns PCA, and estimates normalization parameters
using only its three fit controls. The JSON includes donor scores, both donor
sets and the outcomes of all five declared gates. Run from the repository
root in the paper-watch environment with the HypoAD microglia extract:

```bash
HYPOAD_H5AD=/path/to/hypoad_microglia.h5ad python paper_watch/scripts/hypoad_fit_driver.py --require-gate > hypoad-fit-controls.json
```

A completed run that misses a scientific gate writes its results and exits
with status 1 when `--require-gate` is set. The retained public material
contains aggregate AUROCs; no per-donor score vectors or corrected cohort
results are included here.
