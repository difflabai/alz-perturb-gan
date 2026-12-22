"""Grade mean-to-responder forecasts. All differences use the same orientation."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import responder_fit as fit
    import responder_models as models
    from linked_fit import HERE, SEEDS, STEPS, publish, stamp
    from outside_search import STUDY
require_local(fit, models)
METHOD = "smooth_3000"
SIMPLE = ["zero", "local", "origin", "smooth_linear_3000", "normal"] + (
    ["entropy"] if STUDY == "alz" else []
)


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
    if set(pairs.trial) != set(table.trial):
        raise ValueError("Wrong panel")
    if not table.scope.eq(table.key).all():
        raise ValueError("Wrong split")
    table = table.merge(
        pairs, on=["trial", "drug", "x", "key"], how="inner", validate="1:1"
    )
    if len(table) != len(pairs):
        raise ValueError("Mismatched means")
    simple = pd.concat(models.other_models(pairs), ignore_index=True)
    table = table.merge(simple, on="trial", validate="1:1")
    names += ["normal"] + (["entropy"] if STUDY == "alz" else [])
    if len(table) != len(pairs) or not np.isfinite(table[names]).all().all():
        raise ValueError("Missing estimate")
    table["direction"] = np.sign(table.x) * np.sign(table.y)
    table["supported"] = table.within & (table.x.abs() >= table.minimum_abs_x)
    table["mean_sizes_match"] = (
        table.left_mean_n == pd.to_numeric(table.left_response_n, errors="coerce")
    ) & (table.right_mean_n == pd.to_numeric(table.right_response_n, errors="coerce"))
    table[names] = table[names].clip(-100.0, 100.0)
    return table, names


def score(t, names, scope, references=None):
    references = SIMPLE if references is None else references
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
            "false_five": (t[names].ge(5).mul(t.y.lt(5), axis=0)).sum().to_numpy(),
            "missed_five": (t[names].lt(5).mul(t.y.ge(5), axis=0)).sum().to_numpy(),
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
    best = raw.loc[references].idxmin()
    higher = float(out.set_index("method").at[best, "upper"])
    stable = len(e) > 1 and bool((gaps[METHOD] < gaps[references].min(axis=1)).all())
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
            and raw[METHOD] <= 0.9 * raw[best]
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
    yield "outside", t[~t.within]
    yield "observed_magnitude", t[t.supported]
    yield "equal_denominators", t[t.mean_sizes_match]
    yield "different_or_unknown_denominators", t[~t.mean_sizes_match]
    if STUDY == "alz":
        yield "without_mixed", t[t.trial != "NCT00814658"]
        yield "at_least_20", t[(t.left_mean_n >= 20) & (t.right_mean_n >= 20)]
    if STUDY == "copd":
        yield "both_arms_100_plus", t[(t.left_mean_n >= 100) & (t.right_mean_n >= 100)]
        yield "count_reported", t[t.format == "count"]
    if STUDY == "osteo":
        strict = t.trial.isin(
            ["NCT00541658", "NCT00619957", "NCT00091793", "NCT01343004"]
        )
        yield "strict_gain", t[strict]
        yield "maintain_or_gain", t[~strict]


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
        code={k: stamp(HERE / k) for k in ("responder_eval.py", "responder_models.py")},
        outcomes=stamp(out / "pairs.csv"),
    )
    if STUDY == "osteo" and "NCT01343004" in set(t.trial):
        rows = []
        for offset in (-2.0, 0.0, 2.0):
            changed = t.copy()
            changed.loc[t.trial == "NCT01343004", "y"] += offset
            val = (
                changed[names]
                .subtract(changed.y, axis=0)
                .abs()
                .groupby(t.key)
                .mean()
                .mean()
            )
            rows.append({"shift_in_response": offset, **val.to_dict()})
        files["rounding"] = pd.DataFrame(rows)
    for k, v in files.items():
        publish(out / (k + ".csv"), v, check)
    info["tables"] = {k: stamp(out / (k + ".csv")) for k in files}
    publish(out / "evaluation.json", info, check)
    print(info["scopes"]["all"], flush=True)
    return files


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")

    args = cli.parse_args()

    grade(args.check)
