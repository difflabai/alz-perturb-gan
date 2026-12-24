"""Score paired predictions on donors that had no role in the associated fit.

The output contains aggregated metrics only. No donor-level rows, expression
matrices or trained weights belong in the public report.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

import metrics as mt
from prepare import (
    HISTORICAL,
    PLAN,
    array_file,
    check,
    checked,
    sha,
    split_plan,
)

HERE = Path(__file__).resolve().parent
SEEDS = range(5)
GROUPS = {"original": ["original"], "cv": ["0", "1", "2"]}
STEPS = {"original": [5000, 10000, 20000], "cv": [750, 1500, 3000]}
MANIFEST = {
    "original": ["pca", "jepa", "archived"],
    "cv": ["pca", "jepa", "recon", "raw"],
}


def write_csv(out, rows):
    fields = list(dict.fromkeys(key for r in rows for key in r))
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_split(inputs, fold):
    folder = inputs / fold
    receipt = json.loads((folder / "receipt.json").read_text())
    check(receipt["fold"] == fold, "Unexpected split")
    data = [
        array_file(checked(folder / (k + ".npz"), receipt[k]["sha256"]))
        for k in ("train", "hold")
    ]
    a, b, stages = split_plan(fold)
    for frame, ids in zip(data, (a, b)):
        check(
            list(frame["ids"]) == ids
            and list(frame["stage"]) == [stages[d] for d in ids],
            "Unmatched donor/stage assignment",
        )
    t, v = data
    check(
        not set(t["ids"]) & set(v["ids"])
        and not set(t["row_id"]) & set(v["row_id"])
        and np.array_equal(t["genes"], v["genes"]),
        "Leaking donors, cells or misaligned genes",
    )
    return t, v, receipt["train"]["sha256"]


def read_fit(models, fold, arm, seed, digest):
    p = models / fold / f"{arm}-{seed}"
    r = json.loads((p / "complete.json").read_text())
    study = "original" if fold == HISTORICAL else "cv"
    check(
        r["steps"] == r["curve"][-1]["step"] == STEPS[study][-1]
        and r["training_sha256"] == digest,
        "Partial or wrong fit",
    )
    check(r["arm"] == arm and r["fold"] == fold and r["seed"] == seed, "Wrong receipt")
    check(all(np.isfinite(g) and g > 0 for g in r["gradients"].values()), "Gradients")
    check(
        len(r["weights"]) == 3
        and all(sha(p / k) == v for k, v in r["weights"].items()),
        "Weights changed",
    )
    if arm in ("jepa", "recon"):
        check(r["encoder_state"] and r["encoder_sha256"], "Missing encoder")
    return r


def check_pairs(receipts):
    vals = list(receipts.values())
    if not vals:
        return
    for k in (
        "version",
        "seed",
        "device",
        "split_compute",
        "training_sha256",
        "steps",
        "bags",
        "cells_per_bag",
        "torch_version",
        "source",
    ):
        check(all(r[k] == vals[0][k] for r in vals), f"Unpaired models: {k}")
    for k in ("g", "prior", "d"):
        hashes = {
            r["initial"][k]
            for a, r in receipts.items()
            if not (k == "d" and a == "raw")
        }
        check(len(hashes) == 1, f"Unpaired initialization: {k}")


def prediction(root, fold, arm, s, step, digest, checkpoint, device):
    path = root / fold / f"{arm}-{s}-{step}.npz"
    q = array_file(path)
    n = 65536 if step in (3000, 20000) else 8192
    for key, expected in {
        "arm": arm,
        "seed": s,
        "fold": fold,
        "step": step,
        "training": digest,
        "checkpoint": checkpoint,
        "classifier": sha(root / fold / "classifier.pt"),
        "predictor": sha(HERE / "predict.py"),
        "cells_per_stage": n,
        "device": device,
    }.items():
        check(q[key].item() == expected, f"Prediction mismatch: {key}")
    check(
        q["profile"].shape == (4, 2000)
        and q["probe"].shape == (4, 512, 2000)
        and np.isfinite(q["profile"]).all()
        and np.allclose(q["mixture"].sum(1), 1)
        and np.array_equal(q["block_means"].mean(1), q["profile"]),
        "Invalid generated statistics",
    )
    return q


def eligible_types(a):
    """Original subtype selection is fitted on the archived training group."""
    sizes = np.bincount(
        6 * a["donor"] + a["subtype"], minlength=6 * len(a["stage"])
    ).reshape(-1, 6)
    keep = sizes >= 20
    supported = np.flatnonzero(
        np.all([(keep[a["stage"] == s]).sum(0) >= 3 for s in (0, 3)], 0)
    )
    return supported


def within_type(pred, eligible):
    if not len(eligible):
        return None
    n = pred["mixture"][:, eligible] * pred["cells_per_stage"]
    if np.any(n[[0, 3]] < 100):
        return None
    means = pred["clec_sums"][[0, 3]][:, eligible] / n[[0, 3]]
    return float((means[1] - means[0]).mean())


def combine(errors):
    return {k: np.stack([x[k] for x in errors]) for k in errors[0]}


def arm_fold(train, test, forecasts, *, energy=None):
    sd = train["sd"]
    stage = test["stage"]
    target = mt.donor_profiles(test)
    profiles = np.stack([x["profile"] for x in forecasts])
    high, effects = mt.gene_summary(
        profiles,
        mt.empirical(train)["profile"],
        mt.group_average(target["profile"], stage),
        sd,
        train["genes"],
    )
    results = []
    per_seed = []
    for i, forecast in enumerate(forecasts):
        err = mt.errors(forecast, target, stage, sd)
        if energy is not None:
            err["energy"] = energy(forecast["probe"])
        results.append(err)
        metric = mt.summarize(combine([err]), stage)
        metric.update(clec5a=float(effects[i]))
        if "clec_sums" in forecast:
            metric.update(clec5a_within=within_type(forecast, eligible_types(train)))
        per_seed.append(metric)
    return combine(results), high, per_seed


def summarize_genes(fold_results):
    result = {}
    for k in fold_results[0]:
        if k in ("seeds", "positive"):
            result[k] = sum(g[k] for g in fold_results)
        elif k == "contrast_seed_mse":
            result["contrast_seed_rms"] = (
                float(np.sqrt(np.mean([g[k] for g in fold_results])))
                if fold_results[0][k] is not None
                else None
            )
        elif k == "high_not_ad_rmse":
            result[k] = float(np.sqrt(np.mean([g[k] ** 2 for g in fold_results])))
        elif all(g[k] is not None for g in fold_results):
            result[k] = float(np.mean([g[k] for g in fold_results]))
    return result


def study_scores(args, study, arms, rows, comparisons, gate_genes):
    model_arms = [a for a in arms if a != "archived"]
    all_arms = [*arms, *mt.MEASURED]
    steps = STEPS[study]
    subset = GROUPS[study]
    stage_list, people = [], []
    stats, genes = {}, {}
    archive_pins = json.loads((HERE / "archive_hashes.json").read_text())
    for fold in subset:
        train, test, digest = read_split(args.inputs, fold)
        people.extend(test["ids"])
        stage_list.append(test["stage"])
        energy = mt.Energy(test, train["sd"])
        pairs = {}
        for s in SEEDS:
            group = {a: read_fit(args.models, fold, a, s, digest) for a in model_arms}
            check_pairs(group)
            for a, r in group.items():
                pairs[a, s] = r
                rows["training"].append(
                    {
                        "fold": fold,
                        "arm": a,
                        "seed": s,
                        "release": r["version"],
                        "device": r["device"],
                        "steps": r["steps"],
                        "seconds": r["seconds"],
                        "peak_mib": r["peak_mib"],
                        "grad_g": r["gradients"]["generator"],
                        "grad_theta": r["gradients"]["theta"],
                        "encoder_sha256": r.get("encoder_sha256"),
                        "initial_g": r["initial"]["g"],
                        "initial_prior": r["initial"]["prior"],
                        "initial_d": r["initial"]["d"],
                        "checkpoint_sha256": r["weights"][f"step-{steps[-1]}.pt"],
                    }
                )
        for arm in all_arms:
            for step in [0] if arm in mt.MEASURED else steps:
                final = step in (0, steps[-1])
                if arm in mt.MEASURED:
                    emp = mt.empirical(train, pooled=arm == "pooled")
                    emp["probe"] = mt.sample_observed(train, arm)
                    forecasts = [emp]
                else:
                    forecasts = []
                    for s in SEEDS:
                        checkpoint = (
                            archive_pins[f"{s}-{step}"]
                            if arm == "archived"
                            else pairs[arm, s]["weights"][f"step-{step}.pt"]
                        )
                        q = prediction(
                            args.pred,
                            fold,
                            arm,
                            s,
                            step,
                            digest,
                            checkpoint,
                            args.device,
                        )
                        forecasts.append(q)
                err, high, seed_rows = arm_fold(
                    train, test, forecasts, energy=energy if final else None
                )
                for s, row in enumerate(seed_rows):
                    rows["seeds"].append(
                        dict(
                            fold=fold,
                            arm=arm,
                            step=step,
                            seed=(s if step else None),
                            **row,
                        )
                    )
                stats.setdefault((arm, step), []).append(err)
                genes.setdefault((arm, step), []).append(high)
                rows["folds"].append(
                    dict(
                        fold=fold,
                        arm=arm,
                        step=step,
                        **mt.summarize(err, test["stage"]),
                        **high,
                    )
                )
                del forecasts
        print(f"Scored {study} fold {fold} on {len(test['stage'])} donors.", flush=True)
    stage = np.concatenate(stage_list)
    check(
        len(set(people)) == len(people) == (4 if study == "original" else 37),
        "Donor double count",
    )
    for (arm, step), errors in stats.items():
        all_errors = {k: np.concatenate([e[k] for e in errors], 1) for k in errors[0]}
        stats[arm, step] = all_errors
        gene = summarize_genes(genes[arm, step])
        if step in (0, steps[-1]):
            gate_genes[study, arm] = gene
        result = dict(
            study=study,
            arm=arm,
            step=step,
            donors=len(people),
            **mt.summarize(all_errors, stage),
            **gene,
        )
        rows["results"].append(result)
    if "jepa" in arms:
        for ref in all_arms:
            if ref == "jepa":
                continue
            comp = mt.paired_gain(
                stats[ref, 0 if ref in mt.MEASURED else steps[-1]]["mse"],
                stats["jepa", steps[-1]]["mse"],
                stage,
            )
            comparisons[study, ref] = comp
            rows["comparisons"].append(dict(study=study, reference=ref, **comp))


def score(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = {k: [] for k in ("training", "seeds", "folds", "results", "comparisons")}
    comparisons, genes = {}, {}
    if args.archive_only:
        study_scores(args, "original", ["archived"], rows, comparisons, genes)
    else:
        for study in GROUPS:
            study_scores(args, study, MANIFEST[study], rows, comparisons, genes)
        decision = mt.decision(comparisons, genes)
        print(json.dumps(decision, indent=2))
        (out / "decision.json").write_text(
            json.dumps(decision, indent=2, allow_nan=False) + "\n"
        )
    for name, items in rows.items():
        if items:
            write_csv(out / (name + ".csv"), items)
    row = next(
        r for r in rows["results"] if r["arm"] == "archived" and r["step"] == 20000
    )
    ranking = json.loads(
        (
            PLAN.parent / "primamente_gene_inference_exploratory_ranking_20261108.json"
        ).read_text()
    )
    pooled = next(g for g in ranking["pooled_ranking"] if g["gene"] == "CLEC5A")
    archive = pooled["model_high_minus_NotAD_mean_log1p_panelCP10k"]
    print("Archival CLEC5A, fresh sample, pooled:", archive, row["clec5a_mean"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("inputs", "models", "pred", "out"):
        p.add_argument("--" + name, required=True, type=Path)
    p.add_argument("--device", default="cpu")
    p.add_argument("--archive-only", action="store_true")
    score(p.parse_args())
