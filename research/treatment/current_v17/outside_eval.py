"""Grade additional comparisons only after forecasts are frozen."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import outside_fit as fit
    from outside_fit import OUT, SEEDS, STEPS, publish, read, stamp
    from outside_search import STUDY
require_local(fit)
METHOD = "smooth_3000"
SIMPLE = ["zero", "local", "origin", "smooth_linear_3000"] + (
    ["identity"] if STUDY == "alz" else []
)


def merge(pred, base):
    ids = ["scope", "trial"]
    table = base.copy()
    names = ["zero", "local", "origin"]
    if STUDY == "alz":
        table["identity"] = table.x
        names.append("identity")
    for arm in fit.ARMS:
        for step in STEPS:
            data = pred[(pred.method == arm) & (pred.step == step)]
            for field, tag in [("pred", "_"), ("line", "_linear_")]:
                name = arm + tag + str(step)
                p = data.pivot(index=ids, columns="seed", values=field)
                if (
                    set(p.columns) != set(SEEDS)
                    or p.isna().any().any()
                    or len(p) != len(base)
                ):
                    raise ValueError("Pairing")
                vals = p.rename(columns={k: name + "_" + str(k) for k in SEEDS})
                vals[name] = p.mean(axis=1)
                chosen = list(vals) if step == max(STEPS) else [name]
                table = table.merge(
                    vals[chosen].reset_index(), on=ids, how="left", validate="1:1"
                )
                names.extend(chosen)
    pairs = read(OUT / "observations.csv")
    if not pairs.trial.is_unique or set(pairs.trial) != set(table.trial):
        raise ValueError("Mismatched results")
    meta = [
        "trial",
        "drug",
        "visit",
        "endpoint",
        "known",
        "head_to_head",
        "final",
        "scaled",
        "left_n",
        "right_n",
    ]
    table = table.merge(
        pairs[meta].rename(columns={"scaled": "y"}),
        on=["trial", "drug"],
        how="left",
        validate="1:1",
    )
    x = read(OUT / "predictors.csv")[["trial", "left_n", "right_n"]]
    table = table.merge(
        x, on="trial", suffixes=("_y", "_x"), how="left", validate="1:1"
    )
    table["min_n"] = table[["left_n_x", "right_n_x", "left_n_y", "right_n_y"]].min(
        axis=1
    )
    table["supported"] = table.within & (table.x.abs() >= table.minimum_abs_x)
    table["direction"] = np.sign(table.x) * np.sign(table.y)
    if table[names + ["y"]].isna().any().any():
        raise ValueError("Missing trial")
    return table, names


def score(t, names, scope):
    diff = t[names].subtract(t.y, axis=0)
    e = diff.abs().groupby(t.key).mean()
    raw = e.mean()
    resample = np.random.default_rng(20261221).multinomial(
        len(e), np.full(len(e), 1 / len(e)), size=10000
    )
    delta = e.rsub(e[METHOD], axis=0)
    limits = np.quantile(resample @ delta.to_numpy() / len(e), [0.025, 0.975], axis=0)
    agreement = np.sign(t[names]).mul(np.sign(t.y), axis=0)
    out = pd.DataFrame(
        {
            "scope": scope,
            "method": names,
            "groups": len(e),
            "trials": len(t),
            "mae": raw.to_numpy(),
            "prediction_sd": t[names].std(ddof=0).to_numpy(),
            "outcome_sd": t.y.std(ddof=0),
            "bias": diff.groupby(t.key).mean().mean().to_numpy(),
            "difference": delta.mean().to_numpy(),
            "lower": limits[0],
            "upper": limits[1],
            "correct": agreement.gt(0).sum().to_numpy(),
            "observed_ties": int(t.y.eq(0).sum()),
            "predicted_ties": t[names].eq(0).sum().to_numpy(),
            "better_groups": delta.lt(0).sum().to_numpy(),
        }
    )
    if len(e) == 1:
        out[["lower", "upper"]] = float("nan")
    gaps = pd.DataFrame({"key": e.index, "scope": scope})
    groups = e.reset_index().assign(scope=scope)
    if len(e) > 1:
        gaps = pd.concat(
            [gaps, ((e.sum() - e) / (len(e) - 1)).reset_index(drop=True)], axis=1
        )
    best = raw.loc[SIMPLE].idxmin()
    higher = float(out.set_index("method").at[best, "upper"])
    stable = len(e) > 1 and bool((gaps[METHOD] < gaps[SIMPLE].min(axis=1)).all())
    detail = {
        "holds_each_omission": stable,
        "direction": int(t.direction.gt(0).sum()),
        "direction_tie": int(t.direction.eq(0).sum()),
        "trials": len(t),
        "reference": best,
        "error": raw[METHOD],
        "reference_error": raw[best],
        "groups": len(e),
        "passes": bool(
            len(e) >= 5
            and raw[METHOD] < 0.9 * raw[best]
            and higher < 0
            and stable
            and raw[METHOD] < raw["unpaired_3000"]
            and all(raw[METHOD + "_" + str(s)] < raw[best] for s in SEEDS)
        ),
    }
    return out, groups, gaps, detail


def summarize(t):
    yield "all", t
    yield "within", t[t.within]
    yield "observed_magnitude", t[t.supported]
    yield "earlier_mentions_removed", t[t.known == 0]
    yield "at_least_20", t[t.min_n >= 20]
    if STUDY == "alz":
        yield "adas_adcs", t[t.endpoint == "ADAS-ADCS"]
        yield "no_mci_scale", t[~t.trial.isin(["NCT02240693", "NCT03461276"])]
        yield (
            "medication_not_strategy",
            t[~t.trial.isin(["NCT00120874", "NCT00428389"])],
        )
    if STUDY == "copd":
        yield "both_changes", t[t.final == 0]
        yield "direct", t[t.head_to_head == 1]
        yield "direct_changes", t[(t.head_to_head == 1) & (t.final == 0)]
        yield "different_medicines", t[~t.drug.str.contains("device")]


def grade(check):
    f, _, b = fit.locked()
    t, names = merge(f, b)
    results = {"errors": [], "by_group": [], "omission": []}
    info = {
        "fit": stamp(OUT / "lock.json"),
        "code": {
            k: stamp(OUT.parent / k) for k in ["outside_join.py", "outside_eval.py"]
        },
        "outcomes": stamp(OUT / "observations.csv"),
        "scopes": {},
    }
    for scope, z in summarize(t):
        if z.empty:
            continue
        a, g, u, details = score(z, names, scope)
        info["scopes"][scope] = details
        results["errors"].append(a)
        results["by_group"].append(g)
        if len(g) > 1:
            results["omission"].append(u)
    files = {"graded": t}
    for key, tables in results.items():
        if tables:
            files[key] = pd.concat(tables, ignore_index=True)
    for k, v in files.items():
        publish(OUT / (k + ".csv"), v, check)
    info["tables"] = {k: stamp(OUT / (k + ".csv")) for k in files}
    publish(OUT / "evaluation.json", info, check)
    print(info["scopes"]["all"], flush=True)
    return files


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    grade(cli.parse_args().check)
