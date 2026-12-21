# How to reproduce the five-slot comparison

Use the [current Python setup](RELEASE.md), the three study roots and the [screen inputs](RECHECK_REPLAY.md). Keep the scripts, measured inputs and prior models at the same revision as the report. From this directory the archived split and outputs need no database, model download or GPU to check. Use Python 3.11 with one numerical thread. Keep the study directory first on the import path. The committed tabulations are enough for the normal replay.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PYTHONHASHSEED=0 CUDA_VISIBLE_DEVICES=""
export PYTHONPATH=..:../trial_effects
python -B prior_rank.py --check
python -B prior_evaluate.py --check
python -B prior_context.py --check
python -B -m unittest test_prior_use test_prior_context
```

For a full independent re-extraction, use the same [ChEMBL 37 database](https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_37/) as the first study. Set `CHDC` to its SQLite file. Keep the [US and Canadian product archives](../repurpose/REPLAY.md) together in `PRODUCTS`. Set `MED` to a separate folder and keep the following DrugCentral downloads there.

* [September 2026 database dump](https://unmtid-dbs.net/download/DrugCentral/2027/db_dump/Drugcentral_2026-09-25.pgdump) saved as `structure.pgdump` and the [structure export](https://unmtid-dbs.net/download/DrugCentral/2027/structures.molV3.sdf.gz) using the original filename.
* [Earlier explicit keys](https://unmtid-dbs.net/download/DrugCentral/2021_09_01/structures.smiles.tsv) to audit identity and the [Japanese](https://www.drugcentral.org/static/PMDA_Approved.csv), [EU](https://www.drugcentral.org/static/EMA_Approved.csv) and [US](https://www.drugcentral.org/static/FDA_Approved.csv) historical lists using their original filenames. Only explicit same-release keys verified against the structure file can add a candidate through DrugCentral.
* Export the structures table as a text file with PostgreSQL 16. The reader parses selected fields as data. No database connection is needed. [Source digests](prior_use/roster.json) identify the snapshots. Files at a stable URL can change. The [identity audit](prior_use/identity.csv) and [exact key records](prior_use/all_matches.csv) retain evidence if a newer release replaces them.

```bash
pg_restore -a -t structures -f "$MED/structures.copy" "$MED/structure.pgdump"
( unset PYTHONPATH
  python -B prior_use.py "$CHDC" "$MED" "$PRODUCTS" --check )
python -B prior_fit.py --check
python -B prior_search.py "$W" --check
```

Set `W` to the published [ParticleGAN 0.19.1 wheel](https://pypi.org/project/particlegan/0.19.1/#files). Repeating every fit costs considerably more time than checking the saved proposals. The last command rebuilds 56 fits with two seeds and 1,200 steps per batch. [Training inputs](prior_use/inputs.json) and [locked choices](prior_use/lock.json) have separate receipts. The ranking check reconstructs the training matrices, verifies the actual examples supplied in each round, replays the controls and checks the resulting orders byte for byte. It never uses held calls to decide which score to keep.

The last context table is descriptive. After grading, we joined the available measurements by the full chemical key from each study. A name, partial structure, family or shared target cannot create a link. We label the source form when a parent represents a salt. Blank entries in the other studies mean we could not verify a matched measurement. The table has no effect on training, eligibility or the primary laboratory decisions.
