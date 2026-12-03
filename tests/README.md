# Running the tests

From the repository root:

```bash
python -m pytest            # or plain `pytest`
```

pytest 8.4 or newer is required (`minversion` in `pyproject.toml`). Older
versions load the `-p alz_pytest_plugin` plugin before applying `pythonpath`
and stop at startup with an ImportError.

Root pytest collects `tests/`. The lightweight CI job installs NumPy 1.26.4 and pytest 9.1.1. The report hash check also uses `scripts/report/requirements.txt`. Legacy smoke tests are deselected by default. Their modules may report missing dependencies during collection.

The paper-watch suite runs separately with its research dependencies. When the public data is present, the real-data tests evaluate their scientific thresholds. A clean checkout exercises the synthetic-data tests and lists each missing dataset in the skip summary. CI also tests the packaged NeuroKO model against ParticleGAN 0.12.0.

Missing optional packages can skip tests under `paper_watch/tests/`, the seven legacy modules and `test_empf_conditional_probe.py`. A missing repository module or a broken installed package fails collection or the test. The core microglia and repository tests treat every import failure as an error.

When ParticleGAN is not installed, the repository plugin ([`support/alz_pytest_plugin.py`](support/alz_pytest_plugin.py)) appends the native release target `artifacts/native-releases/particlegan-0.10.0/site-packages` to `sys.path` if it exists. Set `ALZ_PARTICLEGAN_0_10_SITE_PACKAGES` to use another target. The session header prints which ParticleGAN was used.

## Other selections

| Command | What it runs |
| --- | --- |
| `pytest -m legacy_pg080` | Legacy `src/alz_perturb_gan` tests. They need torch and ParticleGAN 0.8.x ([`envs/legacy-pg080.txt`](../envs/legacy-pg080.txt)). Under the native 0.10.0 release, `test_gan.py` and `test_smoke.py` are skipped with the version found. |
| `pytest paper_watch/tests` | Paper-watch tests. Install [the paper-watch recipe](../envs/paper-watch.txt). Supply the public data files to run their corresponding scientific checks. |
| `pytest runtime` | Read-only GPU0 calibration binding tests. They need the local workspace. |

Some research scripts keep their regression tests beside the study. The following
command exercises score admission, development-split identity and incomplete drug
retests on fixtures. Use the paper-watch environment with RDKit and openpyxl installed.

```bash
python -m pytest \
  analysis/coverage_empf_confirm_20261120/test_matched_empirical.py \
  cellgemma-alz/astrocyte-holdout/test_protocol.py \
  paper_watch/drug_screen/test_amyloid_screen.py \
  paper_watch/drug_screen/amyloid_check/test_crosscheck.py
```

The `runtime/` tests are not in the default selection. Outside the original workspace they are skipped with the missing path named:

- All of them read absolute `/ml2/codex-storage/...` paths and the deployed calibration authorization.
- Seven of them build a full calibration source closure. That closure reads the ignored `data/calibration_fold0` inventory at the absolute path the deployed authorization pins. These seven pass only in the checkout that authorization names.

The plugin lives in `tests/support/` and is loaded with `-p`, so no new `conftest.py` is added to the repository root or to `runtime/`. `runtime/binding.py` requires every `*.py` file in those two directories to be pinned in a calibration authorization.

## Markers

| Marker | Meaning |
| --- | --- |
| `legacy_pg080` | Older synthetic smoke study. Deselected by default. |
| `needs_local_workspace` | Needs ignored local inventories or absolute workspace paths. Applied to `runtime/` tests. Skipped with a reason when the workspace is absent, never silently deselected. |
| `needs_particlegan` | Needs the frozen ParticleGAN 0.10.0 site-packages (`tests/test_empf_conditional_probe.py`). Skipped when absent. |
| `needs_data` | Registered for tests that need a local or downloaded dataset. The current paper-watch tests skip through their own data checks. |
| `gpu` | Needs CUDA. Never run in CI. |

## Not collected

The `test_*.py` files in the repository root are protocol scripts for earlier GPU0 calibration studies; `runtime/binding.py` pins them by hash. Eight of the ten import adapters or ParticleGAN builds that are not on any path in a clean checkout. They are not part of any selection, and this setup leaves them unchanged.
