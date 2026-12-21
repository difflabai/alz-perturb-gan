# Reproduce the listed-drug search

The committed tables and [ordered lists](../../rounds/2026-12-15-products/picks.json) are enough to audit choices. The ordinary website build needs no GPU, model or network access. For an exact rerun use the [original release snapshot](https://github.com/difflabai/alz-perturb-gan/tree/3ae72b89de2324680a11a571b43c7f817a589a50/research/treatment/repurpose). Current training uses [0.19.1](../current_v17/RELEASE.md). Use Python 3.11 and [this run’s versions](https://github.com/difflabai/alz-perturb-gan/blob/3ae72b89de2324680a11a571b43c7f817a589a50/research/treatment/repurpose/requirements.txt). The [0.18.1 wheel](https://pypi.org/project/particlegan/0.18.1/) has SHA-256 `6376c5f4698f4a7979edca83673beae8c64060eb024c1145489747b0e6128385`. The profile refits and proposal training ran on CPU.

## Inputs

- Follow [the original reconstruction](https://github.com/difflabai/copd-perturb-gan/blob/f06a5cf14af39a0809f879c407e8a0ed85d2da05/research/treatment/mechanisms/REPLAY.md) for the three project roots, `LINCS`, the exact compound joins and `BRIDGE` cache. The required files in that cache are `eligible.csv`, `linked.csv` and `alz-chemical.npz`. The chemical arrays are verified against [their frozen hashes](../mechanisms/arrays.json). [CellGemma E4B](https://huggingface.co/google/cellgemma-e4b) hidden vectors are already checked in, with the exact drug prompts and model revision documented [here](../mechanisms/inference.json).
- `SOURCE` is the folder with the frozen psychad-neurons.h5ad slice. `CACHE` is a new working directory. `LUNG` points to the COPD repository. The [growth and exposure tables](https://github.com/difflabai/copd-perturb-gan/tree/f06a5cf14af39a0809f879c407e8a0ed85d2da05/research/treatment/reach) are shared by all three projects. The evaluator verifies all three hashes.
- The time-sensitive product step can be skipped with the [committed matches](products.csv) and [universe](universe.csv). To reproduce the exact historical join, put the 1 December 2026 [Health Canada marketed extract](https://www.canada.ca/content/dam/hc-sc/documents/services/drug-product-database/allfiles.zip) in `ca.zip` and the [openFDA NDC export](https://download.open.fda.gov/drug/ndc/drug-ndc-0001-of-0001.json.zip) dated 14 December, last updated 11 December, in `us.zip` in `CACHE`. The URLs change in place. [market.py](market.py) refuses changed snapshots. Keep a new snapshot in a separate study. Only a single human ingredient qualifies. We check package dates and categories in the US and current marketed status in Canada. The table lists one example product identifier per distinct ingredient, route and match type. We keep salt and formulation differences visible.
- RNA comes from [LINCS L1000](https://pmc.ncbi.nlm.nih.gov/articles/PMC5990023/). We use the matched, quality-checked records with directly measured genes in the SigCom matrix. A shared signature across reports is one observation. Plasma estimates are from [Supplementary Data 2](https://www.nature.com/articles/s41467-023-40064-9), growth measurements from [PRISM](https://depmap.org/repurposing/). These are different measurements with different limitations.
- For [the secondary checks](FOLLOWUP.md), use [the original concentration reconstruction](https://github.com/difflabai/copd-perturb-gan/blob/f06a5cf14af39a0809f879c407e8a0ed85d2da05/research/treatment/reach/REPLAY.md) to run `levels.py --source` with the same `BRIDGE`. This builds `$BRIDGE/reach-expression.npz` from the RNA matrix. The script checks the matrix content against the saved digest. The [human neuron table](../../../paper_watch/drug_screen/amyloid_model/held_out.csv) and [identity corrections](../../../paper_watch/drug_screen/amyloid_model/revised_assay_identities.csv) are tracked. Match flagged ingredient names as whole entries before joining parent structures.
- For the [exploratory mechanism counts](target_counts.csv), set `TARGETS` to a folder with the complete `drug_molecule`, `target` and `drug_mechanism_of_action` parquet directories from [Open Targets 26.09](https://ftp.ebi.ac.uk/pub/databases/opentargets/platform/26.09/output/). The [consistency check](consistency.py) verifies their file hashes. It joins children to parents and counts each parent once per gene and recorded action. The same drug can appear under multiple targets.

## Replay in order

Run from this folder. Keep numerical settings consistent. The 0.18.1 profile refits reproduce all original generated supports exactly. We therefore reuse the original CellGemma forward passes. Changing a profile invalidates this shortcut. The new work trains decision weights and the response predictors. We did not fine-tune CellGemma.

```sh
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
mkdir -p "$CACHE"
# Optional when both original product archives are available
# python -B market.py "$CACHE" "$BRIDGE/eligible.csv" .
python -B release.py "$SOURCE" "$CACHE/refits-alz" refits.csv
python -B measurements.py "$LINCS" "$BRIDGE" "$CACHE"
MKL_CBWR=COMPATIBLE python -B search.py alz "$CACHE" "$BRIDGE" --seed 22
MKL_CBWR=COMPATIBLE python -B search.py alz "$CACHE" "$BRIDGE" --seed 251
python -B search.py alz "$CACHE" "$BRIDGE" --freeze
# For a new experiment, commit the protocol, methods, rankings and exact lists before evaluation.
python -B measurements.py "$LINCS" "$BRIDGE" "$CACHE" --evaluate
python -B evaluate.py "$CACHE" "$LUNG/research/treatment/reach"
python -B followup.py "$SOURCE" "$BRIDGE" "$LUNG/research/treatment/reach"
python -B consistency.py "$TARGETS" "$BRIDGE" "$LUNG/research/treatment/reach"
python -B other_cells.py --check
python -B -m unittest -q test_search.py
```

Read [the study plan](PROTOCOL.md) for the thresholds, scope and any amendments. The default CPU math mode is used for the profile refits and final scoring. The two decision searches use MKL compatibility mode.

[Development scores](development.csv) include only development families. [Rankings](rankings.csv) are raw rule scores, in different units. Rank each column independently inside its own listing group. Use only the listed group for the ten-place comparison. The history group has a prior approval record but no matching listing here. The reported precision is average precision over observed outcomes. The comparison uses 5,000 paired family bootstrap samples with seed 12152026. Sample families with replacement, carry all members together and re-rank at the original ten-place budget, allowing repeated draws. Intervals condition on the fitted rules. They do not capture the effects of different training data, model selection or prior inspection.
