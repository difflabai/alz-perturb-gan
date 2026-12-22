"""Compare reconstruction of trial exit differences across withheld drugs."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import completion_fit as fit
    from linked_fit import HERE, SEEDS, STEPS, publish, stamp
require_local(fit)
METHOD = "smooth_3000"
SIMPLE = ["zero", "local", "origin", "copy_serious", "smooth_linear_3000"]


def merge(pred, base):
    ids = ["scope", "trial"]
    table = base.copy()
    names = ["zero", "local", "origin"]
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
    pairs = fit.panel()
    table["size"] = table.scope.str.split("-").str[0]
    if set(table["size"]) != {"half", "full"} or any(
        set(x.trial) != set(pairs.trial) or not x.trial.is_unique
        for _, x in table.groupby("size")
    ):
        raise ValueError("Wrong panel")
    table = table.merge(
        pairs, on=["trial", "drug", "x", "key"], how="left", validate="m:1"
    )
    table["copy_serious"] = table.x
    names += ["copy_serious"]
    if not np.isfinite(table[names + ["y"]]).all().all():
        raise ValueError("Missing estimate")
    table["direction"] = np.sign(table.x) * np.sign(table.y)
    table[names] = table[names].clip(-100.0, 100.0)
    return table, names


def score(t, names, scope):
    diff = t[names].subtract(t.y, axis=0)
    e = diff.abs().groupby(t.key).mean()
    raw = e.mean()
    resample = np.random.default_rng(20261222).multinomial(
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
            "false_two": (t[names].ge(2).mul(t.y.lt(2), axis=0)).sum().to_numpy(),
            "missed_two": (t[names].lt(2).mul(t.y.ge(2), axis=0)).sum().to_numpy(),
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
    results = out.set_index("method")
    detail = {
        "observed_excess": int(t.y.ge(2).sum()),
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
            and raw[METHOD] <= 0.9 * raw[best]
            and higher < 0
            and stable
            and raw[METHOD] < raw["unpaired_3000"]
            and all(
                results.at[METHOD, k] <= results.at[best, k]
                for k in ("false_two", "missed_two")
            )
            and all(raw[METHOD + "_" + str(s)] < raw[best] for s in SEEDS)
        ),
    }
    return out, groups, gaps, detail


def summarize(t):
    for size in ["half", "full"]:
        yield size, t[t["size"] == size]
    full = t[t["size"] == "full"]
    yield "within", full[full.within]
    yield "outside", full[~full.within]
    yield "narrow", full[full.narrow == "yes"]
    yield "other_windows", full[full.narrow != "yes"]


def assess(t, names):
    info = {"scopes": {}}
    results = {"errors": [], "by_group": [], "omission": []}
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
    return files, info


def grade(check):
    out = fit.OUT
    f, _, b = fit.locked()
    t, names = merge(f, b)
    files, info = assess(t, names)
    info.update(
        fit=stamp(out / "lock.json"),
        code={k: stamp(HERE / k) for k in ("completion_eval.py",)},
        outcomes=stamp(out / "pairs.csv"),
    )
    for k, v in files.items():
        publish(out / (k + ".csv"), v, check)
    info["tables"] = {k: stamp(out / (k + ".csv")) for k in files}
    publish(out / "evaluation.json", info, check)
    print(info["scopes"]["full"], flush=True)
    return files


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")

    args = cli.parse_args()

    grade(args.check)
