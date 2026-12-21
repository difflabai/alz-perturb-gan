"""Evaluate sealed predictions on held drugs and flag measurement limits."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_exclude as extra
    import linked_fit as a
    from linked_fit import (
        OUT,
        SEEDS,
        SIMPLE,
        STEPS,
        publish,
        stamp,
    )
require_local(extra)
require_local(a)
MODEL = "v17_3000"
ID = ["trial", "key", "drug", "fold", "size"]


def forecasts(x, models, b):
    r = b.copy()
    names = list(SIMPLE)
    for method in sorted(models.method.unique()):
        for step in STEPS:
            z = models[(models.step == step) & (models.method == method)]
            for field in ("pred", "line"):
                prefix = (
                    method + ("_linear" if field == "line" else "") + "_" + str(step)
                )
                cols = ["trial", "size", "fold"]
                p = z.pivot(index=cols, columns="seed", values=field)
                if set(p.columns) != set(SEEDS) or p.isna().any().any():
                    raise ValueError("Seed coverage")
                pp = p.rename(columns={i: prefix + "_" + str(i) for i in SEEDS})
                pp[prefix] = p.mean(axis=1)
                names.extend(pp.columns)
                r = r.merge(
                    pp.reset_index(), on=cols, how="left", validate="one_to_one"
                )
    r = r.merge(
        x[["trial", "key", "drug", "y"]],
        on=["trial", "key", "drug"],
        how="left",
        validate="many_to_one",
    )
    if r[["x", "y", MODEL]].isna().any().any() or len(r) != len(b):
        raise ValueError("Lost measurement")
    return r, names


def differences(frame, names):
    raw = frame[names].subtract(frame.y, axis=0)
    raw = raw.dropna(axis=1, how="all")
    if raw.isna().any().any() or MODEL not in raw or not len(frame):
        raise ValueError("Unpaired results")
    errors = raw.abs().groupby(frame.key).mean()
    bias = raw.groupby(frame.key).mean().mean()
    rmse = np.sqrt(raw.pow(2).groupby(frame.key).mean().mean())
    scores = errors.mean()
    boot = np.random.default_rng(20261221).multinomial(
        len(errors), np.full(len(errors), 1 / len(errors)), size=10000
    )
    change = errors.subtract(errors[MODEL], axis=0) * -1
    pct = np.quantile(boot @ change.to_numpy() / len(errors), [0.025, 0.975], axis=0)
    summary = pd.DataFrame(
        {
            "trials": len(frame),
            "drugs": len(errors),
            "method": scores.index,
            "mae": scores.to_numpy(),
            "rmse": rmse.to_numpy(),
            "bias": bias.to_numpy(),
            "gain_vs_method": (scores - scores[MODEL]).to_numpy(),
            "model_minus_method": change.mean().to_numpy(),
            "lo": pct[0],
            "hi": pct[1],
            "won": (change < 0).sum().to_numpy(),
            "tied": (change == 0).sum().to_numpy(),
        }
    )
    return summary, errors


def full_coverage(r, x):
    if set(r.trial) != set(x.trial) or len(r) != len(x) or not r.trial.is_unique:
        raise ValueError("Expected one prediction per trial")


def metrics(records, x, r, names, task, size="full"):
    result = r[(r.fold != "joint") & (r["size"] == size)]
    full_coverage(result, x)
    s, d = differences(result, names)
    records.append(s.assign(scope=task))
    return result, s, d


def transfer_flag(s):
    u = s.set_index("method")
    alt = [*SIMPLE, "v17_linear_3000"]
    comp = u.loc[alt].mae.idxmin()
    test = u.loc[comp]
    beats = bool(
        u.at[MODEL, "mae"] < 0.9 * test.mae
        and test.hi < 0
        and all(u.at[MODEL + "_" + str(k), "mae"] < test.mae for k in SEEDS)
        and u.at["broken_3000", "mae"] > u.at[MODEL, "mae"]
    )
    return comp, beats


def denominator_check(x):
    values = x[["x_active_n", "x_control_n", "y_active_n", "y_control_n"]].to_numpy()
    if np.any(values <= 0):
        raise ValueError("Invalid arm size")
    ratio = values[:, :2] / values[:, 2:]
    return (values.min(axis=1) >= 30) & (
        np.minimum(ratio, 1 / ratio).min(axis=1) >= 0.8
    )


def additional(x, r, names, records, check):
    full = r[(r.fold != "joint") & (r["size"] == "full")]
    subsets = {"coverage": denominator_check(x), "absent": x.trial != extra.CASE}
    subsets["same_ranges"] = x.version == "70-78"
    subsets["items_11_23"] = x.trial.isin(
        [
            "NCT00594568",
            "NCT00762411",
            "NCT01955161",
            "NCT02006641",
            "NCT02006654",
            "NCT00710684",
            "NCT03823404",
            "NCT03446001",
            "NCT00708552",
            "NCT02580305",
            "NCT04488419",
            "NCT01703117",
        ]
    )
    for label, mask in subsets.items():
        if np.count_nonzero(mask) == 0:
            raise ValueError("Empty sensitivity")
        sub = x[mask]
        metrics(records, sub, full[full.trial.isin(sub.trial)], names, label)
    small, f, _diag, simple = extra.locked()
    s, cols = forecasts(small, f, simple)
    metrics(records, small, s, cols, "removed_before_fit")
    publish(OUT / "refitted.csv", s, check)
    return {"second_lock": stamp(OUT / "small.json"), "exclusion": extra.CASE}


def analyze(check):
    x, fits, diag, b = a.locked()
    model, names = forecasts(x, fits, b)
    full = model[(model.fold != "joint") & (model["size"] == "full")].copy()
    full_coverage(full, x)
    records = []
    _main, s, d = metrics(records, x, model, names, "primary")
    comp, beats = transfer_flag(s)
    metrics(records, x, model, names, "half", "half")
    per = d.reset_index().merge(
        x[["key", "drug"]].drop_duplicates(), on="key", validate="one_to_one"
    )
    follow = additional(x, model, names, records, check)
    results = pd.concat(records, ignore_index=True)
    diag = diag[diag.fold != "joint"].copy()
    diag["correlation_error"] = (diag.draw_rho - diag.rho).abs()
    diag["sd_error_x"] = (diag.draw_sd_x - 1).abs()
    diag["sd_error_y"] = (diag.draw_sd_y - 1).abs()
    agg = (
        diag.groupby(["method", "size", "step"])[
            ["rho", "draw_rho", "correlation_error", "sd_error_x", "sd_error_y"]
        ]
        .mean()
        .reset_index()
    )
    short = full[
        [
            *ID,
            "x",
            "y",
            "outside",
            *SIMPLE,
            MODEL,
            MODEL + "_22",
            MODEL + "_251",
            "v17_linear_3000",
            "v21_3000",
            "broken_3000",
        ]
    ].copy()
    short["absolute_error"] = (short.y - short[MODEL]).abs()
    short["best_reference_error"] = (short.y - short[comp]).abs()
    short["sign_correct"] = np.sign(short.y) == np.sign(short[MODEL])
    short["seed_gap"] = (short[MODEL + "_22"] - short[MODEL + "_251"]).abs()
    short["measurement_match"] = np.sign(short.x) == np.sign(short.y)
    details = {
        "prediction_lock": stamp(OUT / "lock.json"),
        "selected_reference": comp,
        "meets_development_gate": beats,
        "drug_count": x.key.nunique(),
        "trial_count": len(x),
        "outside_training_range": int(short.outside.sum()),
        "sign_matches": int(short.sign_correct.sum()),
        "inputs_same_direction": int(short.measurement_match.sum()),
        "seed_gap_mean": short.seed_gap.mean(),
        "mae": s[s.method == MODEL].mae.item(),
        "reference_mae": s[s.method == comp].mae.item(),
        "comparison": follow,
    }
    for label, z in [
        ("errors", results),
        ("trials", short),
        ("drug_errors", per),
        ("learning", agg),
        ("all_predictions", model),
    ]:
        publish(OUT / (label + ".csv"), z, check)
    publish(OUT / "evaluation.json", details, check)
    print(details)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    analyze(args.check)
