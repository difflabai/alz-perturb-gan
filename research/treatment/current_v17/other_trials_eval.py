"""Grade additional comparisons only after forecasts are frozen."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import other_trials_fit as fit
    from other_trials_fit import KEYS, OUT, SEEDS, STEPS, publish, read, stamp
require_local(fit)
METHOD = "smooth_3000"
SIMPLE = ["zero", "local", "origin", "smooth_linear_3000"]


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
    pairs = read(OUT / "pairs.csv")
    query = read(OUT / "query.csv")
    pd.testing.assert_frame_equal(query, pairs[KEYS], check_exact=True)
    table = table.merge(pairs, on=KEYS, how="left", validate="m:1")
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
    gaps = pd.DataFrame({"key": e.index, "scope": scope})
    groups = e.reset_index().assign(scope=scope)
    if len(e) > 1:
        gaps = pd.concat(
            [gaps, ((e.sum() - e) / (len(e) - 1)).reset_index(drop=True)], axis=1
        )
    best = raw.loc[SIMPLE].idxmin()
    higher = float(out.set_index("method").at[best, "upper"])
    detail = {
        "reference": best,
        "error": raw[METHOD],
        "reference_error": raw[best],
        "groups": len(e),
        "passes": bool(
            len(e) >= 5
            and raw[METHOD] < 0.9 * raw[best]
            and higher < 0
            and raw[METHOD] < raw["unpaired_3000"]
            and all(raw[METHOD + "_" + str(s)] < raw[best] for s in SEEDS)
        ),
    }
    return out, groups, gaps, detail


def run(check):
    f, _d, b = fit.locked()
    table, names = merge(f, b)
    targets = {k: t for k, t in table.groupby("scope")}
    primary = targets["full"]
    for k, t in primary.groupby("design"):
        targets["design_" + k] = t
    outputs = {"predictions": table}
    details = {
        "lock": stamp(OUT / "lock.json"),
        "outcomes": stamp(OUT / "pairs.csv"),
        "scopes": {},
    }
    results = {"errors": [], "by_group": [], "leave_one_out": []}
    for scope, t in targets.items():
        if not len(t):
            continue
        s, g, u, details["scopes"][scope] = score(t, names, scope)
        results["errors"].append(s)
        results["by_group"].append(g)
        if len(g) > 1:
            results["leave_one_out"].append(u)
    for key, v in results.items():
        outputs[key] = pd.concat(v, ignore_index=True)
    for k, t in outputs.items():
        publish(OUT / (k + ".csv"), t, check)
    publish(OUT / "evaluation.json", details, check)
    print(details["scopes"]["full"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
