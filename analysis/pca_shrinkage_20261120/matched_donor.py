"""Compare within-donor cell dispersion across PCA fit and held-out roles."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "improve_20261109/r5"))
import evaluate as E
from architecture_score import observed_summaries
from shrinkage import PC_BLOCKS, log_sd_ratio


def fixed_effect(held, values):
    """Holdout effect on a complete fold by donor panel, adjusted for fold and donor."""
    held = np.asarray(held, dtype=float)
    if held.ndim != 2 or held.shape[0] != 3 or not np.all(held.sum(0) == 1):
        raise ValueError("each donor must be held out once per three-fold repeat")
    if held.shape != values.shape[:2] or not np.all(np.isfinite(values)):
        raise ValueError("incomplete donor/fold measurements")
    if not np.all((held == 0) | (held == 1)) or np.any(held.sum(1) == 0):
        raise ValueError("each fold must contain held-out donors")
    residual = held - held.mean(0) - held.mean(1, keepdims=True) + held.mean()
    return np.einsum("fd,fdb->b", residual, values) / np.sum(residual**2)


def blocks(values):
    return np.stack([values[..., indices].mean(-1) for indices in PC_BLOCKS.values()], axis=-1)


def labelled(values):
    return dict(zip(PC_BLOCKS, map(float, values)))


def measure(workspace):
    runs = workspace / "runs"
    fold_log_sd, fold_holdout, model, inputs = [], [], [], []
    donor_order = None
    cell_order = {}
    historical = json.loads((HERE / "results.json").read_text())
    for fold in range(9):
        cache = runs / f"improve_20261109/caches/hvg2000/fold{fold}"
        cache_hash = E.sha256(cache / "manifest.json")
        manifest = json.loads((cache / "manifest.json").read_text())
        hashes = manifest["files_SHA256"]
        for name, digest in hashes.items():
            if E.sha256(cache / name) != digest:
                raise ValueError(f"changed cache file {cache / name}")
        real = E.load_real(cache)
        for split in ("train", "heldout"):
            with np.load(cache / split / "metadata.npz", allow_pickle=False) as meta:
                donors, cells = meta["donor"], meta["cell"]
                for donor in meta["donors"]:
                    ids = cells[donors == donor]
                    if not np.array_equal(ids, cell_order.setdefault(donor, ids)):
                        raise ValueError(f"cell identity or order changed for donor {donor}")
        order = np.argsort(real.donors)
        if donor_order is None:
            donor_order = real.donors[order]
        if not np.array_equal(donor_order, real.donors[order]):
            raise ValueError("donor identities differ between folds")
        observed = observed_summaries(real, 64)[..., 50:]
        fold_log_sd.append(blocks(np.log(observed.mean(0)[order])))
        fold_holdout.append(real.is_heldout[order])
        for seed in range(2):
            score_file = runs / f"coverage_empf_confirm_20261120/scores/fold{fold}/seed{seed}/score.json"
            score = json.loads(score_file.read_text())
            anchor = score["hashes"]["cache_anchor"]
            if (score["fold"], score["seed"]) != (fold, seed) or anchor != {
                "manifest_sha256": cache_hash, "payload_sha256": hashes
            }:
                raise ValueError(f"cache or provenance mismatch for {score_file}")
            readout = score["readouts"]["A" if (fold, seed) == (0, 0) else "A_cli"]
            path = workspace / readout["path"]
            if E.sha256(path) != readout["sha256"] or readout["mode"] != "cellshape@0.5:biascal:stagehalf":
                raise ValueError(f"wrong archive for {score_file}")
            generated = E.align_generated(E.load_generated(path), real)
            samples = E.MX.pc_bag_summary(generated["pcs"][real.is_heldout])[..., 50:]
            ratio = log_sd_ratio(samples, observed[:, real.is_heldout])
            means = labelled(blocks(ratio).mean(0))
            if (fold, seed) == (0, 0):
                pilot = historical["views"]["a_original"]["G0"]
                if any(abs(v - pilot[k]["log_sd_ratio"]["mean"]) > 1e-10 for k, v in means.items()):
                    raise ValueError("fold 0 default differs from the published pilot")
            model.append(dict(fold=fold, seed=seed, n=len(ratio), log_sd_ratio=means))
            inputs.append(dict(fold=fold, seed=seed, score_sha256=E.sha256(score_file),
                               manifest_sha256=cache_hash, archive_sha256=readout["sha256"]))
    effects = []
    heldout = np.stack(fold_holdout)
    values = np.stack(fold_log_sd)
    for start in range(0, 9, 3):
        scope = slice(start, start + 3)
        effect = fixed_effect(heldout[scope], values[scope])
        effects.append(dict(folds=list(range(start, start + 3)), heldout_log_sd_change=labelled(effect)))
    return dict(n_donors=len(donor_order), repeats=effects, fits=model, input_hashes=inputs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(json.dumps(measure(args.workspace), indent=2, allow_nan=False) + "\n")
