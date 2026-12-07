# Does pitavastatin merit a functional test in Alzheimer's disease?

Pitavastatin calcium activated a stathmin-2 (STMN2) reporter at a nominal EC50 of 0.120 µM in a 2026 preprint. The compound therefore supplies a direct test of an earlier Alzheimer’s program prediction. Its cell-count-adjusted potency was less certain, and the preprint's human cortical neurite result came from cerivastatin. **Keep pitavastatin in a blinded laboratory comparison with fluvastatin and pravastatin. Advancing it beyond that comparison requires preserved branches and electrical function at measured free concentrations attainable in brain.** [Original preprint and workbook](https://pmc.ncbi.nlm.nih.gov/articles/PMC13119319/) · [Earlier tau and survival ranking](../../paper_watch/drug_screen/market/README.md)

![Held-out statin reporter potencies compared with frozen predictions, and concentrations of pitavastatin in plasma and reporter assays](potency.png)

Left, measured half-maximal reporter concentrations and back-transformed mean log-potency forecasts. Right, each line joins two published mean peak plasma concentrations after a single 4 mg dose, or the corresponding estimates of unbound drug. The open circle marks the cell-normalized estimate that missed the prespecified fit criterion. The plasma and assay measurements came from different studies. [Compound data](s2_statins.csv) · [Exposure calculations](exposure.json)

## What was measured in the screen?

Nolan and colleagues measured a 24-hour luminescence response in a human neuroblastoma line with mutant TDP-43. They selected 52 compounds for dose response over 0.03–83 µM. Their first sheet contains 11,895 distinct wells and 5,422 distinct name strings after case and whitespace normalization. The paper describes 11,985 unique compounds. Names alone cannot establish the number of unique structures. We linked sheets by well and compound identity. Of 45 nonstatins, 20 had both an original well and a finite published mean EC50, 15 lacked a matching well and 10 had censored means. Technical replicates belong to the same compound. One of the 20 development compounds and three of seven statins had an EC50 at or below 1 µM. [Linkage and exclusions](link_audit.csv) · [Methods and Supplementary Tables 1–3](https://pmc.ncbi.nlm.nih.gov/articles/PMC13119319/)

| Ingredient | Initial reporter EC50, µM | Follow-up per-cell EC50, µM | Per-cell fit R² |
| --- | ---: | ---: | ---: |
| Cerivastatin | 0.081 | 0.146 | 0.602 |
| Pitavastatin calcium | 0.120 | 0.207 | 0.591 |
| Fluvastatin sodium | 0.644 | 1.546 | 0.806 |
| Mevastatin | 1.514 | 2.127 | 0.924 |
| Atorvastatin | 2.078 | 3.240 | 0.791 |
| Simvastatin | 2.978 | 1.574 | 0.610 |
| Lovastatin | 24.923 | 1.553 | 0.725 |

All seven initial values lie within the reported dilution range. Pitavastatin's three initial estimates were 0.101, 0.125 and 0.135 µM. In the independent follow-up assay its raw estimate was 0.104 µM. Adjusting that readout for cell count gave 0.207 µM. Only fluvastatin sodium and mevastatin passed the frozen per-cell fit rule of positive slope and R² ≥0.80. Pravastatin, its sodium and lactone forms, both rosuvastatin preparations and three nonstatin lipid controls had per-cell results reported as >25 µM. The supplementary table reports fitted parameters and limits, which precludes refitting uncertainty from well-level dose curves. [All 17 follow-up preparations](s3_per_cell.csv) · [Prespecified criteria](PROTOCOL.md)

## Did the model select the right compounds?

All seven statins were held out together. We trained the primary and challenger ALZ Unified v17 models on screen-replicate A, using PyPI ParticleGAN 0.16.2, two seeds, 3,000 updates and training-only scaling. The original compound list and its approximate ordering were visible. We froze forecasts before extracting any numerical statin potency. Three folds held out whole nonstatin compounds during development. [Model specification](../replication_priorities/inputs/formulation.json) · [Forecast freeze](https://github.com/difflabai/alz-perturb-gan/commit/71cecde07b60a97af89e5c2320c1f3deaaadafaa)

| Forecast | Nonstatin mean absolute error, log₁₀ µM | Held-out statin error, log₁₀ µM | Brier score for EC50 ≤1 µM in statins | Two most potent statins recovered in two slots |
| --- | ---: | ---: | ---: | ---: |
| Primary ParticleGAN | 0.426 | 1.222 | 0.390 | 1 |
| Challenger ParticleGAN | 0.431 | 1.223 | 0.397 | 1 |
| Linear regression | 0.375 | 1.197 | 0.388 | 1 |
| Empirical distribution by screen-score group | 0.443 | 1.202 | 0.379 | 0.40 |
| Pooled empirical distribution | 0.418 | 1.208 | 0.388 | 0.57 |

The primary model forecast 15.22–15.40 µM for every statin. Its two slots went to pitavastatin and atorvastatin, recovering pitavastatin and missing cerivastatin. Linear regression also recovered one. Ranking by the initial replicate A score alone recovered neither. Fractional hits split ties at the cutoff. The primary model's nonstatin error was 0.424, 0.426 and 0.426 at 750, 1,500 and 3,000 updates. Both variants missed the shift in potency when moving to statins. The earlier structure model had ranked pitavastatin fourth among 319 chemically distinct unseen drugs and predicted it would miss both tau and ATP criteria. STMN2 measures a different biological response and leaves that prediction open. [Scores and learning curves](scores.json) · [Original structure predictions](../../paper_watch/drug_screen/market/README.md)

## Which neurons grew?

In preprint Figure 3O, human iPSC-derived cortical neurons exposed to **cerivastatin** had approximately 1.30 times control outgrowth per cell and 1.35 times control branch count per cell after 48 hours. Nine images per well contributed to the measurements across two experiments. Panel O does not label a concentration or supply independent Alzheimer’s donor outcomes. Figure 3P shows approximately 51, 73, 73 and 83 mm/mm² of neurite length in growth-factor-restricted motor neurons from a sporadic ALS line at vehicle and 0.01, 0.1 and 1 µM cerivastatin after 72 hours. In differentiated SH-SY5Y cells (panel N), total neurite length at 10 µM was about 1.37 times vehicle for cerivastatin, 1.30 for simvastatin and 0.99 for pravastatin. We recovered all 18 bars in two renderings of the same figure. Images and wells do not establish the fraction of independent donors who respond. Cerivastatin was withdrawn after reports of severe muscle toxicity and serves as a laboratory reference. [Figure 3 and methods](https://pmc.ncbi.nlm.nih.gov/articles/PMC13119319/) · [Two-rendering extraction](morphology.json) · [FDA withdrawal record](https://public-inspection.federalregister.gov/2017-17510.pdf)

Pitavastatin itself increased dendrite growth and survival at 1 and 15 µM in a published rat cortical-neuron study of oxygen–glucose deprivation. In a separate study, Figure 3B showed no reduction in injury-induced apoptosis at 0.5–150 µM pitavastatin across primary human neurons and two cell lines. Neither study established recovery of human neuronal firing in Alzheimer's disease. In the independent EPA assay, human cortical neurons from one donor exposed to **atorvastatin calcium** had 69% less neurite length and 12% fewer counted neurons at 0.1 µM. At 1 and 3 µM, bracketing that material's 1.696 µM per-cell reporter estimate, neurite length was 93% and 95% lower and counts were 46% and 21% lower. Exposure began during outgrowth two hours after plating. Different drugs, cell types, maturation stages and exposure durations limit transfer between assays. [Cui et al.](https://pubmed.ncbi.nlm.nih.gov/29544396/) · [Wang et al., Figure 3B](https://pmc.ncbi.nlm.nih.gov/articles/PMC9419152/) · [EPA concentration-level observations](../../paper_watch/drug_screen/neuronal_tolerance/tau_retest_dose_medians.csv)

## Can human exposure support an Alzheimer’s treatment decision?

The FDA clinical pharmacology review reports a mean total pitavastatin peak of 82 ng/mL after 4 mg. A separate study reported 232.91 ng/mL in 11 healthy volunteers at that dose, peaking at 0.79 hours on average. With the label's measured mean unbound fraction of 0.6% and the parent acid molecular weight of 421.46 g/mol, the **estimated free plasma peaks are 1.17 and 3.32 nM**. These are cross-study estimates. The 207 nM cell-normalized EC50 is a nominal concentration. If unbound brain equaled unbound plasma at the peak, the fraction unbound in culture at this EC50 would need to be approximately 0.56–1.60% for the free concentrations to match. Neither free culture concentration nor unbound human brain exposure was measured in these sources. [FDA pharmacology review](https://www.accessdata.fda.gov/drugsatfda_docs/nda/2017/208379Orig1s000ClinPharmR.pdf) · [Single- and repeated-dose PK, Table I](https://pmc.ncbi.nlm.nih.gov/articles/PMC4460194/) · [Livalo prescribing information](https://dailymed.nlm.nih.gov/dailymed/drugInfo.cfm?setid=44dcbf97-99ec-427c-ba50-207e0069d6d2) · [FDA GSRS parent substance](https://precision.fda.gov/ginas/app/ui/substances/M5681Q5F9P)

Among 181 people with HIV co-enrolled in REPRIEVE and HAILO, 88 were randomized to pitavastatin and 93 to placebo. Over a median 2.3 years, changes in the composite cognitive score and its constituent tests were small and similar between groups. This population provides a randomized cognitive comparison. An Alzheimer’s memory or independence benefit remains unestablished. [Erlandson et al.](https://pubmed.ncbi.nlm.nih.gov/40528406/)

**Next decision.** Pitavastatin merits measuring free exposure and testing mature donor neurons alongside fluvastatin as a tau and reporter comparator, pravastatin as a reporter-negative comparator, and vehicle. Follow neurite structure, firing and viable cells together after a documented deficit. Stop prioritizing a compound if its reporter effect occurs only above achievable free exposure or coexists with impaired function. Only a replicated functional window would justify further development.

## Reproduce

From this directory, run the following with NumPy, openpyxl, Pillow, Matplotlib, Poppler and the shared ALZ CPU training environment installed. Source extraction checks published files by SHA-256. The two exposure sources describe different groups. Replay reconstructs every saved final draw array from model weights.

```sh
python -B source.py
python -B target.py
python -B morphology.py
python -B exposure.py
python -B replay.py
python -B forecast.py
python -B score.py
python -B figure.py
```

For a complete refit, run `python -B fit.py FOLD VARIANT SEED` for folds `-1` (all nonstatins), 0, 1 and 2, for both variants and seeds 22 and 251. Each run checks the latest published PyPI wheel and compares all resulting arrays with the archive. [Training](fit.py) · [Saved model states](weights/)
