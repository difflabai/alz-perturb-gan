# Build and inspect the public research report

The report is a static site in `docs/`, published from `main` by GitHub Pages. It has no build-time GPU dependency, external runtime service, remote JavaScript, or tracking. The committed evidence is anonymous aggregate output, not raw cells or donor-level metadata.

## Rebuild from committed results

Python 3.11+ is required. The published figures were made with Python 3.11.17, NumPy 1.26.4, Matplotlib 3.10.9 and fontTools 4.66.1, before the pins moved to newer releases.

```bash
python3 -m pip install -r scripts/report/requirements.txt
python3 scripts/report/build_report.py
python3 scripts/report/build_report.py --check
python3 -m http.server 8765 --directory docs
```

Open `http://localhost:8765/microglia.html`. Modify `report.template.html` rather than the generated `docs/microglia.html`. Styles and explorer behavior live in `docs/report.css` and `docs/report.js`.

The builder reads nine committed analysis JSON files and `docs/evidence/stage-profiles.json`. It exports all 2,000 gene results to CSV/JSON, embeds the same data in the page, and renders five scientific figures to SVG and PNG with Matplotlib. It checks every gene's four-stage profile against its independently aggregated endpoint contrast, screen counts, hashes, duplicate HTML IDs, internal anchors, local asset paths, and public exports for machine paths/known donor-ID prefixes. Exact figure bytes may vary with plotting dependencies/fonts; the manifest records the artifacts produced by the current build.

## Verify the explorer

Node 24.15+ (or another Node version supported by the pinned jsdom dependency):

```bash
npm ci --prefix scripts/report
npm test --prefix scripts/report
node --check docs/report.js
```

The DOM-engine verification exercises the actual exported data, evidence filters, gene selection, accessible profile descriptions, numerical values, absent genes, sorting, and pagination. It is not a visual browser test. No browser preview was available in the publishing session; scientific chart PNGs were visually inspected and the HTML/assets were served locally for HTTP checks. Responsive CSS is included, but desktop/mobile rendering still merits a browser review.

## Original stage-profile export

`export_stage_profiles.py` is only needed to reconstruct the committed anonymous profiles from the original completed inference artifacts:

```bash
python3 scripts/report/export_stage_profiles.py --state artifacts/primamente-t005-gene-inference-recovery-v1-20261108
```

Those retained artifacts and raw datasets are not bundled with the public repository. The export contains per-gene real stage means and per-model stage means, never individual donor records or raw generated cells. Source hashes and all endpoint reconstructions are checked by the report build. The 2026-11-08 study snapshot is rooted at research commit `89fa5ea`; the public repository also preserves the earlier experiment history.

## Brand assets and dataset context

The report uses the official [DiffLab brand kit](https://branding.difflab.ai/): unmodified logo assets, navy/amber/paper tokens, and locally served Space Grotesk, Inter, and JetBrains Mono. Brand asset origins and hashes are in `docs/brand/manifest.json`; font licenses are bundled. Scientific chart text is rendered as vector paths for consistent typography. The main story is concise; the explorer opens expanded by default, and the full methods sit in an expandable section. The displayed dataset is explicitly SEA-AD, an independent proof of concept that does not use Prima Mente’s forthcoming challenge atlas.

Styles, scripts, and images receive content-versioned URLs in generated HTML so readers receive the assets that match each published revision. The main page focuses on model-versus-observation fit; resampling remains an empirical calibration reference inside the methods disclosure.

## Investigate a gene-level fit error

`python3 scripts/report/audit_gene_fit.py` reconstructs PPARG from raw training counts and all 160 frozen inference summaries, checking hashes and the plotted profiles. It requires the original retained data and SciPy, and writes only anonymous aggregates to `docs/evidence/pparg-fit-audit.json`. No models are loaded or trained. The explorer labels association support separately from expression fit and displays mean absolute profile error. PPARG’s excess zeros persist in the pooled analysis as well as the selected subtypes, so subtype assignments alone do not explain the discrepancy. This does not prove an optimization or biological cause.
