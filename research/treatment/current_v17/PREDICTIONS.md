# Could CellGemma match a drug to its effect on brain cells?

**Where we got the starting cells mattered.** Using untreated cells from the experiment, Google’s CellGemma matched the drug to the right gene changes 66% of the time. With our ParticleGAN model of older brain tissue, it got 45%. A real first reading did best at 88%.

We’d use the lab reading when we have one. For an untested drug we’d check the control-cell result in a different study first. Knowing which drug caused a change tells us nothing yet about preserving memory or daily independence.

![On the same comparison, ParticleGAN with CellGemma matched 45%, control cells with CellGemma matched 66% and the first lab reading matched 88%.](../../../docs/gene-matching.svg)

## What we asked the models to do

Imagine two drugs and two sets of gene changes. The labels have fallen off. Can we put them back correctly? A guess gets 50%. For every pair we asked whether the predicted differences across the same 16,044 genes pointed toward the correct labels.

We took [57 compounds](predicted/compounds.csv) from [a 24-hour neural cell study](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE164788). We used both 1 and 10 µM, which can be far above free concentrations in people. We compared drugs on the same plate at the same amount, kept related chemicals out of comparisons and gave each plate and amount equal weight. The 1,672 comparisons reuse the same 52 chemical families. They are not independent experiments.

## What changed the result?

We gave [CellGemma](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76) a drug name, structure, concentration and a starting pattern of gene activity. First we used the model’s probability for each gene going up or down as its first prediction. That gives one score per gene without sampling a list. This is a narrow measure of the model’s preference.

| Starting pattern | Correct matches | 95% range | Correct amount |
| --- | ---: | ---: | ---: |
| Our ParticleGAN brain model | 44.5% | 34.1–54.8% | 43.9% |
| Direct brain measurements | 44.8% | 34.8–54.8% | 40.4% |
| Same compression without ParticleGAN | 44.5% | 34.3–54.7% | 36.8% |
| Brain reference group | 45.9% | 35.7–56.0% | 43.9% |
| **The lab’s control cells** | **65.6%** | **56.8–73.9%** | **59.6%** |
| Controls plus ParticleGAN | 65.1% | 56.3–73.5% | 61.4% |
| Controls plus direct difference | 65.5% | 57.0–73.5% | 47.4% |
| Controls plus compressed difference | 66.3% | 57.9–74.3% | 54.4% |
| First treated well versus the rest | 87.6% | 81.5–93.0% | 80.7% |

The control cells received solvent alone. Their scores were 67.6%, 57.0%, 72.4% and 65.3% across the four comparisons. Compared with the ParticleGAN brain profile the gain was **21.1 percentage points** (paired 95% range 8.2 to 33.9). Adding a brain difference back to the controls changed little. The higher result could reflect a closer match to this cell line, better input scaling or experimental conditions. We haven’t isolated those explanations.

**The primary test failed.** Our [ParticleGAN 0.19.0 Unified v21 model](CONTEXT.md) missed the [predefined 55% target](PREDICTION_PLAN.md) and scored above guessing in one of four groups. Our previous prompt gave 44.8%. Rescaling the starting profiles did not fix it. The control-cell result is a secondary comparison. The measured first well is a separate benchmark with access to a real treated sample. The amount column asks whether we could put two responses to the *same* drug in order.

## Does asking for a longer answer help?

We also had CellGemma generate actual lists three times. With the ParticleGAN brain profile the short lists got **52.4%** (42.2–61.7%), longer lists **58.6%** (47.4–68.9%). The three longer runs alone got 56.4%, 60.4% and 58.1%. Using the direct brain difference got 60.8% and using control cells got 53.3% with the longer lists. That change in ordering is another reason to test the control-cell advantage elsewhere.

We kept every run. Of 1,728 lists including blanks, 1,667 hit 320 tokens and 1,275 hit 2,048. Median valid terms rose from 150 to 955. At the longer limit the number of distinct genes ranged from 2 to 969. We dropped unfinished last words and canceled opposite signs for the same gene. In the first-prediction test we covered 90.0% of probability on average. Initial stop probability stayed below one in a billion. We did not scale the remaining mass to one.

[Results by plate and seed](predicted/matches.csv) · [Paired differences](predicted/paired.csv) · [First predictions](predicted/first/stats.csv) · [Generated lists and stopping points](predicted/generated/stats.csv) · [Decision](predicted/decision.json)

## What could still be wrong?

* This was a retrospective comparison in a mixed neural culture. We required three retained wells at both concentrations. That can exclude drugs that leave few cells or little RNA. Age, disease and cell mixture also differ from the brain samples.
* A match can reflect a general response to stress. Check that we can distinguish drugs after accounting for that, and compare controls from the same and different cells in a separate screen. A treatment lead would still need a measured benefit in viable neurons at a plausible free exposure.
* A single dose pair in one assay can’t establish dose response, safety or what reaches the brain. No drug decision changed.

## Verify the experiment

We saved the [plan](https://github.com/difflabai/alz-perturb-gan/commit/5ddd4c65), [inputs](https://github.com/difflabai/alz-perturb-gan/commit/b809922e), [first predictions](https://github.com/difflabai/alz-perturb-gan/commit/506d23e1) and [sampled lists](https://github.com/difflabai/alz-perturb-gan/commit/d16269ba) before matching. The ranges use 10,000 paired resamples of whole families with predictions fixed. Exact self-matches scored 100%. Shuffling drug labels within plates 1,000 times gave [49.9%](predicted/controls.json) on average.

Two replay checks stopped before scoring. Three of the locked genes were absent from the retained counts table. We verified their presence in the full sparse archive, confirmed zero observations in the selected samples and retained the zero columns. Reading empty concentration fields as text also broke numeric comparison. We used the original numeric parser and verified every sample, well count, library total and the earlier landmark counts. Neither correction changed the prediction files.

Use the [project environment](../README.md), [counts file](../neural/REPLAY.md) and [pinned HGNC table](../tissue_check/REPLAY.md). Set GEMMA to the local pinned snapshot and COUNTS and HGNC to those two files. Run from this directory with the three project roots set. The model verification steps read the saved outputs without a GPU.

```sh
export PYTHONPATH=..:../trial_effects
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python -B gene_inputs.py "$GEMMA" "$COUNTS" "$HGNC" --check
python -B gene_first.py "$GEMMA" --check
python -B gene_generate.py "$GEMMA" --check
python -B gene_match.py "$COUNTS" "$HGNC" --check
python -B gene_chart.py --check
python -B -m unittest test_gene_match
```

To redo inference, add `--cache` with a separate empty external directory to each of the first-prediction and generation commands on the [recorded hardware and model setup](predicted/generated/run.json). The first-prediction step checks cached and full-prompt inference. The lowest checked cosine was 0.997. The [1,384 input hashes](predicted/inputs.csv) include the old prompts and blanks.
