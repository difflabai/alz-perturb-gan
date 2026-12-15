# DiffLab treatment research format

The Alzheimer's, osteoporosis and COPD programs use the same report and scoring convention. Each program keeps the disease-specific clinical goal, eligible population, comparator, harms and measurement scale in its own study design. See the [Alzheimer’s](https://github.com/difflabai/alz-perturb-gan), [osteoporosis](https://github.com/difflabai/osteoporosis-perturb-gan) and [COPD](https://github.com/difflabai/copd-perturb-gan) projects.

## Find and identify candidates

Begin with a specific loss of function, the people affected and the observation that would justify changing care or running the next experiment. Identify plausible causes, the direction and timing of intervention and at least one alternative explanation. Search for ways to change that process, including existing medicines from any country, repurposing candidates, experimental agents and non-drug interventions. A mechanism can be useful to test even when no product is available.

Record prior human experience, formulation, region, current availability and regulatory status separately when known. These inform feasibility and safety. No approval list, country or trial phase determines entry into the mechanism search. A particular study can restrict its inputs for an explicit measurement question. Report who and what that study leaves out.

| Route into the library | Search and record | Evidence that earns a retest |
| --- | --- | --- |
| Defined drug or small molecule | Start with a measured effect, target action or perturbation, in either direction. Reconcile identity, stereochemistry, parent, salts and active metabolites in [ChEMBL](https://www.ebi.ac.uk/chembl/) or the primary study. Check human use in trial results and local sources for the exact route and formulation. Record failed and discontinued programs too. | Replicate the relevant function with credible active exposure and tolerable harms. Calibrate against an effective treatment and a failed comparator where possible. |
| Custom research peptide | Search primary human-cell or target studies and trial registries for a named parent with a functional readout. Record the exact peptide identity, stereochemistry, termini, modifications, formulation, purity, stability, and whether it is investigational, marketed or proposed. Give each new analogue its own ID and retain the parent as a comparator. [Guide to Pharmacology](https://www.guidetopharmacology.org/) · [ClinicalTrials.gov](https://clinicaltrials.gov/) | Compare the parent or proposed analogue with vehicle and an inactive control under blinded conditions. Measure function, stability, tissue exposure and toxicity. Activity of the parent remains evidence about that parent. |
| Supplement | Search by chemically defined ingredient and synonyms. Record the product, label version, ingredients, form, route and lot where available. Track mixtures as mixtures. Check population, baseline nutrient status and interacting medicines against the original trial. [NIH Dietary Supplement Label Database](https://dsld.od.nih.gov/) · [PubMed](https://pubmed.ncbi.nlm.nih.gov/) | Replicate a relevant endpoint with a verified formulation at a tolerated exposure. A null clinical trial counts for the population and outcome it tested. An OTC drug listing and a supplement label establish different things. |
| Behavior, environment or device | Describe the process, intervention components, intensity, adherence, access and credible control. Include non-commercial interventions. | Test function and harms under conditions people can sustain. Separate practice effects and the extra contact time where possible. |

Each candidate record identifies the material, source, evidence level, population or specimen, comparator, direction, exposure, harms, and the decision that the next result can change. Mark missing fields as unknown. Retain exact IDs in the full rankings. A compound can have several records when the endpoint or formulation changes.

## Rank and improve

1. Name the patient decision and specify a single measurable outcome for the current round. Record whether it is a model prediction, measured RNA, cell function, structure or a patient outcome. Define a minimum useful effect and tolerable harm before scoring. A repair claim needs a pretreatment deficit and subsequent recovery against the untreated course.
2. Freeze the candidate universe, identities, exclusions, test budget K, hit threshold and tie rule. Fit preprocessing inside training folds. Withhold entire interventions or chemical families for an unseen-drug claim, entire people for a new-donor claim, and an independent cohort or lab for transfer. Count the people or compounds actually tested. Record cells and stochastic draws separately.
3. Give a simple evidence-based ranking and each challenger the same candidate pool and K slots. Publish a dated commit with the exact lists and the endpoint definition before unlocking the test results. Assay their union blind, along with vehicle, positive and harm controls. Count common picks for both lists. Treat uncertain or missing outcomes explicitly.
4. Rank methods by confirmed hits per K on the same round. Report the number of unresolved slots, list overlap, and uncertainty at the biological unit appropriate to the claim. A missing outcome leaves the yield between confirmed hits/K and (confirmed hits + unresolved)/K. These bounds measure missingness. Use a paired donor or chemical-family analysis for sampling uncertainty. If reporting probabilities, check calibration on independent outcomes.
5. Change one ranking feature or assay assumption at a time on development data. Log the rationale, predictions, failures, new measurement, and comparison with the incumbent. Freeze the revision and test on fresh outcomes. Promote when it clears the prespecified useful gain over the incumbent with acceptable uncertainty, exposure and harms. Retain ties and losses. Repeated inspection turns a test set into development data.

For each proposed peptide analogue, name the specific shortcoming in its parent (for example, inadequate stability) and change one property at a time. Compare with the parent at matched active exposure. Record unchanged function or higher toxicity as a failed design.

Use the candidate leaderboard to choose what to measure. Use the benchmark leaderboard to choose how to rank. Compare hit rates only within rounds sharing an endpoint, eligibility rules and test budget. Disease-specific study protocols take precedence for archived results.

## Lead with our drug search

The question is whether an existing medicine could help with this disease. Start with what we found by comparing representations of the drugs and disease. Name the most informative lead, what our screen actually measured and what prevents a stronger conclusion. A negative result or a miss by the model can change the next experiment. Put earlier trials and external work in the archive and link to the original measurements where used.

- In `RESEARCH.md`, put **Drug search** first and **Model test** second. Each contains a short level-three heading, a plain-language finding, a chart with meaningful alternative text, an interpretation, a decision or question and a line of sources. Separate these six blocks with blank lines. Use `docs/search.svg` and `docs/methods.svg` respectively.
- For drugs, distinguish listing, exact material, predicted response, measured RNA, plausible active exposure, cell health, functional effect and benefit to people. Identify the selection rule for every plotted row. A blank measurement and a measured miss are different. Report the model’s misses as well as its picks.
- For models, give the same eligible drugs and budget to simpler comparisons. Include repeats and a comparison that removes ParticleGAN’s contribution. Explain whether that changes a drug choice. Keep failed fits and earlier formulations identifiable.
- Follow with **What did the models add?** and **Next experiment**, then **Earlier results** and the four historical sections. Keep old clinical and laboratory charts reachable from Earlier results. The site’s medicine lookup and CSV come from the study records. Keep every eligible medicine available even without JavaScript.
- Match the first result and chart in both READMEs. The treatment README also explains what would advance or stop the candidate. Read values from the study files in `research/figures.py` and `research/explorer.py`. Check the chart, table and controls on narrow screens.

Run `python3 -B research/build.py` to refresh the report and charts, then `python3 -B research/build.py --check` and `python3 -B research/test_charts.py`. Review changes to the source data separately from presentation edits.

## Replay or open a round

From the repository root, run `python3 -B research/build.py` with Pandoc 3.8 installed to replay the archived selections, refresh the table in `RESEARCH.md`, write the individual results and input hash to `docs/leaderboard.json`, and build the branded landing page. Run `python3 -B research/build.py --check` to detect stale outputs. The shared source comprises this protocol, the scorer, builder, chart renderer and tests, medicine lookup, page template, link filter and stylesheet. Keep these files in sync across the three projects when changing the format. Each project keeps its own round in `research/round.py` and chart inputs in `research/figures.py`.

For a fresh round, save method names and ordered intervention IDs in a JSON object such as `{"baseline":["a","b"],"challenger":["c","b"]}`. Commit this file and the protocol before reading outcomes. Record one independently adjudicated row per intervention in a CSV with columns `id,outcome` and values `pass`, `fail` or `unknown`. Missing IDs are join errors. Retain donor-level measurements alongside this adjudication. Register each follow-up in `research/rounds/<date-and-name>/` with `picks.json` and `round.json`. The latter stores the `title`, `endpoint`, `design`, and `source` (a repository-relative path to the protocol or source measurements). Rebuild to display the pending round. After adjudication, add `outcomes.csv` to the same directory and rebuild. The report appends the new table alongside prior rounds and records input hashes. Commit the freeze before adding outcomes. Label historical replays as retrospective.

```sh
python3 -B research/score.py picks.json outcomes.csv > scores.json
```

The HTML uses the official DiffLab lockup, design tokens, Space Grotesk, Inter and JetBrains Mono. The report works without JavaScript. [DiffLab brand guide](https://branding.difflab.ai/)
