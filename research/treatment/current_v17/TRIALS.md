# Did the Alzheimer’s picks help memory or everyday function?

**Galantamine was the one positive small molecule in this test. Three methods all found it. Slower decline appeared in two donanemab trials too, outside that model’s scope. We haven’t identified a new treatment.** These are results of a retrospective search. No new medicine cleared our research checks.

[Read the individual comparisons](READINGS.md) · [What we fixed in advance](MULTI_PLAN.md) · [All scores](multi/results.csv)

![With CellGemma all three inputs found 1 in 4. On target genes alone all found 0 in 5. Two ParticleGAN comparisons were open.](../../../docs/more-trials.svg)

## Four identical choices, one clear result

We asked Google’s CellGemma about each molecule using a ParticleGAN profile, a compressed profile and measured gene activity. Every version put the same four drugs in its first four slots. Of 15 eligible small molecules, just one passed our chosen comparison, nine missed and five were open. A random four would include the one confirmed result about 27% of the time.

| Our ParticleGAN order | Selected result versus placebo | What it means |
|---|---|---|
| [Elenbecestat, 50 mg](https://clinicaltrials.gov/study/NCT02956486?tab=results) | −0.17 points on CDR-SB, up to month 24, P 0.385 | No clear difference in a combined thinking and daily function score |
| [Galantamine, 16 mg](https://clinicaltrials.gov/study/NCT00814801?tab=results) | −1.49 points on ADAS-J Cog at 24 weeks, 95% interval −2.64 to −0.34 | Less impairment on this thinking test |
| [Memantine, 20 mg](https://clinicaltrials.gov/study/NCT00857649?tab=results) | −0.48 points on the Severe Impairment Battery at 24 weeks, P 0.603 | This dose and group missed. [A different study](https://clinicaltrials.gov/study/NCT00322153?tab=results) with 28 mg extended release did find a difference |
| [Semagacestat, 100 mg](https://clinicaltrials.gov/study/NCT00594568?tab=results) | +1.10 points on ADAS-Cog at 76 weeks, P 0.134 | No clear benefit. Serious events in 123/507 vs 72/501 in the initial treatment period. The [trial stopped early](https://pubmed.ncbi.nlm.nih.gov/23883379/) |

**Galantamine** also had a 0.73 point advantage on a different thinking test, the MMSE, in the [two-year study](https://pubmed.ncbi.nlm.nih.gov/24591834/). That study stopped early. Both findings are consistent with an effect on symptoms. Neither shows restoration of earlier independence. [Digestive side effects](https://pubmed.ncbi.nlm.nih.gov/39498781/) can limit tolerability. These are existing clinical findings, recovered in a retrospective test.

## What held up on everyday function?

**Donanemab** is an antibody outside our small molecule prompts. In early symptomatic disease the difference on a combined thinking and everyday function scale was [3.20 points](https://pubmed.ncbi.nlm.nih.gov/33720637/) and [2.92 points overall](https://pubmed.ncbi.nlm.nih.gov/37459141/) at 76 weeks. Both groups declined. Brain swelling is an important risk. We found two positive pairs in ten comparisons of the two largest trials per drug and type of outcome, including galantamine. Six pairs missed twice, memantine split and piromelatine remained unresolved.

**The available comparisons limit what we can learn.** Of 24 drugs in the target ranking, two passed, 16 missed and six were open. ParticleGAN, compression and direct change found zero confirmed hits in five. ParticleGAN had two unknowns. A tie across several drugs affects which ones entered the five. Sharing credit at that boundary gives 0.8 of a hit. Among the nine small molecules absent from the earlier trial panel, ParticleGAN with CellGemma found zero in four with two open.

**Next decision.** Compare like stages and exposures, including any existing treatment. The [rivastigmine patch study](https://pmc.ncbi.nlm.nih.gov/articles/PMC3199883/) illustrates the problem. The first patch size missed on the thinking test (5 cm², P 0.063). The other passed (10 cm², P 0.005). A single score per molecule cannot separate them. A lead should be tested for preservation of daily function, tolerability and memory over time.

## How we recovered comparisons

We added **25 trials**. With the [earlier panel](../trial_effects/README.md), that gives [46 trials for 34 drugs](multi/combined.csv) in the main comparison. Matched reports filled in missing tests for one trial here. The new ranking used one additional study for each of 24 drugs, spanning 15 distinct sets of targets and 42 gene symbols. We report a repeat check only when two trials studied the same drug and type of outcome.

Across all three projects, 61 eligible studies with multiple treatment arms and 29 smaller studies from the original screen added 90 distinct trials to 50 previous ones. Of the 92 records inspected in detail including the separate walking and symptom checks, 25 lacked any registered analysis for the chosen outcome. We matched 28 arm comparisons to [published studies or reviews](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/current_v17/multi/papers.csv) for 18 of those 25. One additional study had an analysis of a different contrast. Three trials masked the order of the doses. Those three remain open even though none of the reported arms passed.

We chose the largest additional trial per drug. We used the first eligible group in protocol order, one placebo and one preselected primary comparison. The other amounts are [sensitivity checks](multi/all_arms.csv). We retained the [original scoring convention](../trial_effects/SCORING.md) for direction, two-sided P below 0.05 or a favorable 95% interval. The ledger labels credible intervals separately. A positive result is specific to one test. We do not claim every primary outcome passed or that these tests correct for all comparisons. We do not pool effects across doses or diseases.

## How we tested the models

* We [locked the inputs](https://github.com/difflabai/alz-perturb-gan/commit/4130a7035d63fd78ccfbac95cce6e6b2de6b48aa) and [published the picks](https://github.com/difflabai/alz-perturb-gan/commit/7601836351cb02d3fde4cac7432358ce66838b90) before retrieving the new set of results. These are public trials. Seven of the 50 new ranking studies appeared in six earlier review files. Prior knowledge, other sources and model pretraining remain possible. We show results excluding those studies and separately restricting to previously absent drugs.
* The main test uses the largest absolute [change in a drug target](multi/genes.csv) in the [matched tissue profiles](CONTEXT.md) from ParticleGAN 0.19.0, Unified v21. Both diagnostic groups contributed to each training update. The score ignores direction of drug action. Missing genes get zero with coverage flags. We tested the same patients and genes using direct measurements and simple compression.
* For 15 small molecules we also ran [Google CellGemma E4B](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) with the verified structures, the four tissue inputs and a blank per input. We read the probability of each of 16,337 exact single-token genes after the first positive or negative sign. We subtracted the blank and scored alignment against the reverse disease pattern. This approximation leaves out later genes. [Eight checks](multi/first/stats.csv) had cosine similarity above 0.995 to a forward pass without prefix reuse. That checks computation. It says nothing about benefit. The shared 1 µM prompt is a model input only.
* We compared the [same number of picks](multi/credits.csv), including simple controls such as how many drugs share a target. [Results](multi/results.csv) include shared credit for ties, linked bounds for unknown outcomes, precision across the resolved ranking, checks by outcome and omission of shared genes where possible. A common drug has the same outcome under every method. Neither test met the [rule for expanding the ranking study](multi/decision.json).

## Reproduce the comparison

The [screen](multi/screen.csv) uses Open Targets 26.09 and the ClinicalTrials.gov API 2.0.5 protocol snapshot processed 11 December 2026. The [entry criteria](multi/context_hashes.csv) and [outcome records](multi/results_hashes.csv) use 18 December 2026 with matching study update dates. We transformed the records and manually checked group mappings. Live records can change. See the [API](https://clinicaltrials.gov/data-api/api) and [terms](https://clinicaltrials.gov/terms-conditions).

Run `python -B multi_guide.py --check` and `python -B multi_plot.py --check` here to verify the reading guide and chart offline. For the full audit, set LUNG, BONE, NEURON, TARGETS, GEMMA and TRIALS as in the [registry replay](../trial_effects/REPLAY.md). Use the pinned treatment environment and the original local caches for exact verification. The [shared readers](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/current_v17/multi_review.py) and [group map](https://github.com/difflabai/copd-perturb-gan/blob/main/research/treatment/current_v17/multi/arms.txt) live in COPD. Run each command from the indicated project's `research/treatment/current_v17` directory.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
# COPD
python -B multi_screen.py --check
python -B multi_collect.py context
python -B multi_people.py --check
# Each project
python -B multi_inputs.py "$GEMMA" --check
python -B multi_first.py "$GEMMA" --check
python -B multi_rank.py --check
# COPD
python -B multi_collect.py results
python -B multi_review.py --check
# Each project
python -B multi_score.py --check
python -B test_multi.py
```

The `multi_first.py` check reads the saved predictions. To rerun inference add `--cache` with a new external directory per project and a compatible GPU. For new data the collection commands accept `--download`. Verify record versions before comparing outputs.
