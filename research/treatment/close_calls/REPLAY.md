# Reproduce the selective comparisons

[Design](https://github.com/difflabai/alz-perturb-gan/blob/5df0e452945b508874d4db3dd39ede508a94da09/research/treatment/close_calls/PLAN.md) · [Frozen predictions](https://github.com/difflabai/alz-perturb-gan/blob/b8e7ad6e69e1018c3e8e974edfa2d6cb98411f21/research/treatment/close_calls/lock.json) · [What changed](README.md)

This is a retrospective check of a sorting rule. The data, earlier predictions, published summaries and some overlap counts were already known. We saved the development fits, evaluation rows and hashes of all new predictions before scoring. We do not use these labels as substitutes for observations of safety, cell function, symptoms or recovery.

## Replay

Use Python 3.11 on CPU with the [pinned environment](../repurpose/requirements.txt). Use the committed archive when checking the lock. The two optional fit checks need the full environment. Use the same numerical libraries and single-thread settings as in the [previous comparison](../plate_references/REPLAY.md). Hashes include exact floating-point prediction bytes. Recreating the rule matrix in its original memory layout avoids small changes from summation order when loading the CSV alone.

~~~sh
set -e
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONHASHSEED=0
unset MKL_CBWR
sha256sum -c --quiet SHA256SUMS
python3 -B matches.py --check
python3 -B lock.py --check
python3 -B score.py --check
python3 -B audit.py --check
python3 -B -m unittest test_close
python3 -B fit.py 22 --check
python3 -B fit.py 251 --check
~~~

## Read the data

* [Sources and coverage](eligibility.csv) start from the [previous pair map](../plate_references/REPLAY.md). Keep the same first eligible connected source pair, then use the first remaining control-qualified plate by the same fixed hash for each repeat. Positions or experiment groups must both change to enter those sensitivity checks. For unpaired observations we only require distinct plates, with no added graph restriction on the second ones. The [history](history_counts.csv) uses the earlier wider-plate identity and main exposure review. The [cases](cases.csv.gz) table has one row per pair and concentration. A row can support both a repeat check and an external check. Never add them as independent observations.
* [Other lab](../borrow_cells/REPLAY.md) refers to Ginkgo Datapoints / Virtual Cell Pharmacology Initiative ReFRAME data from the Calibr-Skaggs collection at Scripps Research. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Derived scores are aligned and normalized as in the earlier comparison. Used only as an outcome here. The first 13 archived model inputs are computed independently of this lab. We drop joint transfer. We use four first-plate contrasts along with 12 forecasts to obtain [16 signed inputs](selective.py), each transformed with tanh of ten times the difference. Ginkgo availability restricts eligibility for the second-lab check. It never enters ranking or model selection. Earlier work and pretrained networks may already know these drugs.
* [Search](fit.py) optimizes the top quarter by absolute prediction, giving each contributing drug equal weight. We used both primary ParticleGAN 0.18.1 unified_v17 searches. [Seed 22](history_22.csv) and [seed 251](history_251.csv) completed in draw-score order with no retries. On fold 3, the 24 final proposals per seed made just one distinct set of selections with signs in each run. This is limited diversity. The same final weights under measured substitutions and all other methods are in [the rules](rules.csv). Agreement uses the smaller absolute raw or adjusted signal when both agree, otherwise zero. Other cells and CellGemma are archived single-input controls.
* [Scoring](score.py) recreates the locked predictions first. For each question and concentration group, rank all eligible **pair and concentration** rows by absolute margin, round the retained count up, and break ties by the original row. This allows a test of 25% coverage on a new batch without using the outcomes. It does not define a universal numerical threshold. Give ties half. Normalize partners, levels and then drugs within the chosen set. [Predictions for the selected quarter](quarter.csv.gz) index [outcomes](outcomes.csv.gz) from row zero. [Coverage curves](performance.csv.gz) include every planned fraction. [Shared-set checks](same_pairs.csv) keep the raw quarter fixed. [The named audit](pairs.csv.gz) includes the high-level comparisons for the three main checks. Growth recorded nearby is the earlier panel measure within a factor of two of the test dose.
* [Ranges](ranges.csv) cover the main rules. Use the same positive exponential weight for each family in either position. Independently repeat this over target plates, once per distinct plate within a comparison. Multiply the original equal-drug contributions by these factors and renormalize in each draw. All comparisons and subsets use a paired draw within a question. The 95% intervals are descriptive, conditional on the selected pairs and trained models. They do not cover model selection, source reuse or differences between people. External scores have no comparable target plate map. They give only a family range. A pass for a single row is insufficient, see [the decision across checks](PLAN.md). Counts of drug and lab comparisons never increase the number of people studied.
