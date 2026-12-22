"""Check estimates on recovered trial counts without refitting or using their exit rates."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import completion_audit as audit
    import completion_fit as fit
    from linked_fit import HERE, SEEDS, STEPS, publish, stamp

require_local(fit, audit)
OUT = fit.OUT


def load_draw(path, seed, log):
    if stamp(path) != log.params_sha256:
        raise ValueError("Stale generator")
    model = fit.a.model(seed, "v17")
    with np.load(path, allow_pickle=False) as weights:
        for prefix, block in (("G", model.G), ("prior", model.prior)):
            block.load_state_dict(
                {
                    name: torch.from_numpy(weights[prefix + "." + name])
                    if torch.is_tensor(value)
                    else json.loads(str(weights[prefix + "." + name]))
                    for name, value in block.state_dict().items()
                },
                strict=True,
            )
    g = fit.a.draw(model, seed)
    if fit.a.digest(g.tobytes()) != log.draw_sha256:
        raise ValueError("Changed draws")
    return g


def targets():
    audit.run(True)
    data = {r["trial"]: r for r in audit.rows(OUT / "outcomes.csv")}
    _, added = audit.recovered(data)
    table = pd.DataFrame(
        [
            {
                "trial": n,
                "key": r["parent"],
                "drug": r["drug"],
                "x": float(r["serious_per_100"]),
                "y": r["ae_per_100"],
                "lower": r["ae_lower"],
                "upper": r["ae_upper"],
            }
            for n, r in added.items()
        ]
    )
    if not table.trial.is_unique or not np.isfinite(table[["x", "y"]]).all().all():
        raise ValueError("Verify additions")
    return table


def queries(t, q):
    if list(q.columns) != fit.KEYS or set(q.trial) & set(t.trial):
        raise ValueError("Use only missing comparisons and no exit information")
    for s in fit.scopes(t):
        if not s.startswith("full-"):
            continue
        train, held = fit.folds(t, s)
        out = q[q.key.isin(held.key) | ~q.key.isin(t.key)]
        if set(train.key) & set(out.key) or set(train.drug) & set(out.drug):
            raise ValueError("Drug overlap")
        if len(out):
            yield s, out.reset_index(drop=True)


def run(cache, check):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, diag, _ = fit.locked()
    t = fit.panel()
    extra = targets()
    order = fit.tasks()
    results = []
    for scope, q in queries(t, extra[fit.KEYS]):
        _, _, train, _, sd, _ = fit.training(scope)
        a = fit.a.simple(train, q)[["zero", "origin", "local"]]
        b = fit.a.simple(train, q.assign(x=-q.x))[["zero", "origin", "local"]]
        result = pd.concat([q, (a - b) / 2], axis=1).assign(
            copy_serious=q.x, scope=scope
        )
        for arm in fit.ARMS:
            predictions = []
            lines = []
            for seed in SEEDS:
                job = order.index((scope, arm, seed))
                logs = diag[
                    (diag.scope == scope)
                    & (diag.method == arm)
                    & (diag.seed == seed)
                    & (diag.step == max(STEPS))
                ]
                if len(logs) != 1:
                    raise ValueError("Expected one final fit")
                path = cache / f"net-{job}" / f"{max(STEPS)}.npz"
                draw = load_draw(path, seed, logs.iloc[0])
                values = fit.paired.predict(q, draw, sd)
                predictions.append(values.pred)
                lines.append(values.line)
                result[arm + "_" + str(seed)] = values.pred
            result[arm] = np.mean(predictions, axis=0)
            result[arm + "_linear"] = np.mean(lines, axis=0)
        results.append(result)
    raw = pd.concat(results, ignore_index=True)
    expected = {
        n: (1 if k in set(t.key) else 4)
        for n, k in extra[["trial", "key"]].itertuples(index=False, name=None)
    }
    cols = [x for x in raw if x not in fit.KEYS + ["scope"]]
    if (
        raw.groupby("trial").scope.nunique().to_dict() != expected
        or raw.duplicated(["trial", "scope"]).any()
        or not np.isfinite(raw[cols]).all().all()
    ):
        raise ValueError("Check fold coverage")
    per_trial = raw.groupby("trial")[cols].mean().clip(-100, 100).reset_index()
    summary = extra.merge(per_trial, on="trial", validate="1:1")
    for name in cols:
        summary["error_" + name] = abs(summary[name] - summary.y)
    publish(OUT / "extra_predictions.csv", raw, check)
    publish(OUT / "extra_check.csv", summary, check)
    digest = {
        p.name: stamp(p)
        for p in (
            OUT / "extra_predictions.csv",
            OUT / "extra_check.csv",
            OUT / "audit.json",
            OUT / "lock.json",
            HERE / "completion_transfer.py",
            HERE / "COMPLETION_ADDITIONS.md",
        )
    }
    publish(OUT / "extra.json", digest, check)
    print(
        summary[
            ["trial", "drug", "y", "smooth", "origin", "local", "copy_serious"]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    run(args.cache, args.check)
