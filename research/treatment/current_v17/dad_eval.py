"""Grade locked forecasts against DAD, keeping secondary arms out of the trial count."""

import argparse
import json

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import dad_data as data
    import dad_fit as fit
    import dad_screen as screen
    import other_trials_eval as prev
    from dad_fit import HERE, OUT, SEEDS, STEPS, publish, read, stamp
require_local(fit, prev, data, screen)
METHOD = prev.METHOD
SIMPLE = prev.SIMPLE
TABLES = ("predictions", "errors", "by_drug", "without", "ranking", "alternates")


def merge(pred, base):
    ids = ["scope", "trial"]
    table = base.copy()
    names = ["zero", "local", "origin"]
    for arm in fit.ARMS:
        for step in STEPS:
            section = pred[(pred.method == arm) & (pred.step == step)]
            for field, tag in [("pred", "_"), ("line", "_linear_")]:
                name = arm + tag + str(step)
                p = section.pivot(index=ids, columns="seed", values=field)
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

    p = read(OUT / "pairs.csv")
    query = data.query(p)
    pd.testing.assert_frame_equal(query, read(OUT / "query.csv"), check_exact=True)
    h = p.rename(columns={"trial": "study"}).assign(trial=query.trial)
    out = table.merge(h, on=fit.KEYS, how="left", validate="1:1")
    if out[names + ["y"]].isna().any().any() or len(out) != len(p):
        raise ValueError("Missing prediction")
    return out, names


def check_scope(z, names, scope):
    if not z.study.is_unique or not z.role.eq("primary").all():
        raise ValueError("Reused study")
    stats, errors, leave, _ = prev.score(z, names, scope)
    base = stats.set_index("method").loc[SIMPLE]
    main = stats.set_index("method").at[METHOD, "mae"]
    seeds = [METHOD + "_" + str(k) for k in SEEDS]
    all_beat = stats.set_index("method").loc[seeds, "mae"].max() < base.mae.min()
    omit = len(leave) > 1 and leave[METHOD].lt(leave[SIMPLE].min(axis=1)).all()
    detail = {
        "n": len(z),
        "drugs": z.key.nunique(),
        "estimate": main,
        "reference": base.mae.idxmin(),
        "error": base.mae.min(),
        "both_seeds": bool(all_beat),
        "every_omission": bool(omit),
        "all_intervals": bool(base.upper.lt(0).all()),
        "passed": bool(
            z.key.nunique() >= 5
            and main < base.mae.min()
            and base.upper.lt(0).all()
            and all_beat
            and omit
        ),
    }
    return stats, errors, leave, detail


def ranks(t):
    if json.loads(screen.LOCK.read_bytes()) != screen.receipt():
        raise ValueError("Changed picks")
    for_screen = t[t.role.isin(["primary", "donepezil"])]
    if for_screen.duplicated(["key", "study"]).any():
        raise ValueError("Multiple doses")
    b = for_screen.groupby("key").y.agg(["mean", "size", "min", "max"]).reset_index()
    order = read(OUT / "screen.csv").merge(b, on="key", how="left", validate="m:1")
    if order["mean"].isna().any():
        raise ValueError("Missing contrast")
    order["observed_rank"] = (
        order.groupby(["pool", "method"])["mean"]
        .rank(ascending=False, method="min")
        .astype(int)
    )
    return order


def receipt():
    files = [
        HERE / "dad_eval.py",
        HERE / "other_trials_eval.py",
        screen.LOCK,
        OUT / "lock.json",
        OUT / "pairs.csv",
        OUT / "results.json",
        *[OUT / (k + ".csv") for k in TABLES],
    ]
    return {str(k.relative_to(HERE)): stamp(k) for k in files}


def run(check):
    f, _, b = fit.locked()
    v, names = merge(f, b)
    p = v[v.role == "primary"]
    if not p.study.is_unique or len(p) != 11 or p.key.nunique() != 7:
        raise ValueError("One comparison per trial required")
    scopes = {
        "primary": p,
        "excluding_MMSE": p[p.study != data.GL],
        "week24": p[p.visit == "Week 24"],
    }
    info = {}
    dest = [[], [], []]
    for name, sub in scopes.items():
        *results, details = check_scope(sub, names, name)
        for out, z in zip(dest, results, strict=True):
            out.append(z)
        info[name] = details
    secondary = v[v.role != "primary"].merge(
        p[["study", "x", "y", METHOD]].rename(
            columns={"x": "main_x", "y": "main_y", METHOD: "main_prediction"}
        ),
        on="study",
        validate="m:1",
    )
    secondary = secondary[
        [
            "study",
            "key",
            "role",
            "drug",
            "visit",
            "y_active",
            "y_control",
            "x",
            "y",
            METHOD,
            "main_x",
            "main_y",
            "main_prediction",
        ]
    ].copy()
    secondary["matched_direction"] = (secondary[METHOD] - secondary.main_prediction) * (
        secondary.y - secondary.main_y
    ) > 0
    parts = [v, *[pd.concat(q, ignore_index=True) for q in dest], ranks(v), secondary]
    for name, t in zip(TABLES, parts, strict=True):
        publish(OUT / (name + ".csv"), t, check)
    publish(OUT / "results.json", info, check)
    publish(OUT / "evaluation.json", receipt(), check)
    print(info, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
