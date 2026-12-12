# Replay the drug and patient comparisons

Use the three PR checkouts together. The shared reader, ranking and model code live in [COPD PR 120](https://github.com/difflabai/copd-perturb-gan/pull/120). Start in its `research/treatment/trial_effects` directory. Use Python 3.11 in the COPD treatment environment. Set LUNG, BONE, NEURON, GEMMA and TARGETS following [the Open Targets replay](https://github.com/difflabai/copd-perturb-gan/blob/research/treatment-focus/research/treatment/human_targets/REPLAY.md). Set TRIALS and MEDROOT to separate local directories outside the checkouts. Put the pinned CellGemma snapshot in the Hugging Face cache. The code checks the existing three ParticleGAN model sources, recipe, release and saved representations.

## Inputs and timing

Use the [ClinicalTrials.gov API](https://clinicaltrials.gov/data-api/api) and [terms](https://clinicaltrials.gov/terms-conditions). The aggregate records here are derived from the 11 December 2026 processing snapshot, API 2.0.5. The information has been transformed, checked and summarized. [Protocol](protocol_hashes.csv.gz), [eligibility](context_hashes.csv) and [results](results_hashes.csv) manifests identify the exact inputs by hash, version and study dates. The study links point to live records. New data can legitimately differ. Use the original cache for exact replay. Downloading on a later date will not reconstruct an old version.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -B registry.py --download
python -B screen.py
python -B collect.py context --download
python -B populations.py
python -B trial_rank.py
python -B infer_trials.py
cd ../transfer
python -B artifacts.py "$MEDROOT" --source model
python -B forward.py
python -B transfer.py
cd ../trial_effects
python -B collect.py results --download
python -B adjudicate.py
python -B secondary.py
python -B ledger.py
python -B retrieve.py
python -B alveolar_trials.py
python -B -m unittest test_source test_panels test_retrieval test_alveolar test_verdict
cd ../transfer
python -B compare.py
python -B -m unittest test_transfer test_compare
```

With an existing snapshot omit `--download`. The results reader checks that study revision dates match. The optional US exports in [the download inventory](../transfer/sources.sha256) played no part in the comparison and can be omitted. Only the chemical checkpoint and its configuration and tokenizer enter this analysis. Neither prior use nor approval is an outcome label. Source revisions include Open Targets 26.09, [ChemBERTa](https://huggingface.co/DeepChem/ChemBERTa-77M-MTR/tree/66b895cab8adebea0cb59a8effa66b2020f204ca) and [CellGemma](https://huggingface.co/google/cellgemma-e4b/tree/6212145e0131d3744171739ea5232afc6aaa7c76).

To replay just the rankings against the saved outcomes, use `retrieve.py`, `alveolar_trials.py` and `../transfer/compare.py` after setting the paths. The last command rechecks the chemical networks against the saved arrays and requires the local ChemBERTa weights and Open Targets inputs. The other scripts check the generated token files, bfloat16 vectors and hashes. For new inference use a separate copy, omit the saved draw directory, run `infer_trials.py --generate --write --device cuda:0` and use `forward.py --forward --device cuda:0` with an empty vector cache. The original runs used an RTX A6000, bfloat16, and the pinned package versions. Other runtimes can change samples and floating point values. The archived runs are the test of record.

## Reading the labels

- The first trial screening and drug selection used protocols and registration fields only. The trial outcomes were downloaded after all three rankings were committed. Earlier exposure to published findings makes the comparison retrospective.
- [Review keys](review.txt) specify active then placebo group suffixes, zero-based analysis index or source, scale, displayed means or counts and exceptions. Outcome numbers in the table are one-based. We check the endpoint and visit, exact displayed values and both group IDs. A safety table has its own group order. Safety counts refer to affected participants and denominators. Where exposure periods differ from the endpoint, use the linked record and row note. The table cannot adjudicate causality, background rates or late harms.
- [Publication values](papers.csv) supplement seven studies without a posted statistical comparison for the selected outcome. Each datum is attributed to the linked trial publication. Reproduction verifies transcription and classification against our review. It cannot independently confirm every judgment about the original article.
- A conventional comparison with a two-sided 95% interval or superiority test contributes to [the decision](https://github.com/difflabai/copd-perturb-gan/blob/7615206/research/treatment/trial_effects/verdict.py). We used standard reported superiority tests in the absence of a stated alternative tail. We excluded explicitly one-sided P values, the posterior probability in UK432097 and other confidence levels from that threshold. The UK432097 two-sided 95% credible interval was usable under the registered interval rule. [The alternative analysis](../transfer/comparison.csv) withholds it entirely. When a registry entry gave only a comparison P value, the displayed difference comes from the published arm values and can differ from a fitted estimate.
- [Secondary measurements](secondary.txt) were reviewed after inspecting primary results. Their source columns are descriptive. An analysis index of `-` means we did not extract a test. Numbers analyzed are the posted table denominators or visit counts when specified. The additional measures cannot promote a miss, and no multiplicity claim is made for the group of trials. The 50 primary results include both clinical outcomes and surrogate changes. They cannot be treated as exchangeable measurements of one underlying benefit.
