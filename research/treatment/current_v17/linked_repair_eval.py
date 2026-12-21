"""Evaluate training-only selection on exactly the original held drugs."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_eval as e
    import linked_repair as r
    from linked_repair import GROUP, OUT, SEEDS, TIMES, publish, read, stamp
require_local(r, e)

MAIN = "v17_selected"
OLD = e.MODEL
SIMPLE = [*e.SIMPLE, "v17_linear_3000"]


def table(frame, pred, mom, size):
    base = frame[
        ["trial", "key", "drug", "fold", "x", "y", "outside", *SIMPLE, OLD]
    ].copy()
    base["size"] = size
    names = [*SIMPLE]
    keys = [*GROUP, "step"]
    t = pred[pred["size"] == size].merge(
        mom[keys + ["selected"]], on=keys, how="left", validate="m:1"
    )
    if t.selected.isna().any():
        raise ValueError("No checkpoint")
    for arm in sorted(t.method.unique()):
        q = t[t.method == arm]
        for choice in [*TIMES, "selected"]:
            prefix = arm + "_" + str(choice)
            v = q[q.selected if choice == "selected" else q.step == choice]
            ix = ["trial", "fold"]
            p = v.pivot(index=ix, columns="seed", values="pred")
            if (
                p.isna().any().any()
                or set(p.columns) != set(SEEDS)
                or len(p) != len(frame)
            ):
                raise ValueError("Unpaired seeds")
            vals = p.rename(columns={s: prefix + "_" + str(s) for s in SEEDS})
            vals[prefix] = p.mean(axis=1)
            if prefix == OLD:
                np.testing.assert_allclose(
                    base.set_index(ix)[OLD].loc[p.index],
                    vals[prefix],
                    rtol=1e-12,
                    atol=1e-14,
                )
                base = base.drop(columns=OLD)
            keep = [prefix] if choice not in ("selected", max(TIMES)) else list(vals)
            names.extend(keep)
            base = base.merge(
                vals[keep].reset_index(), on=ix, how="left", validate="1:1"
            )
    if base[names].isna().any().any():
        raise ValueError("Prediction omitted")
    return base, names


def evaluate(t, names, main=MAIN, control="broken_selected"):
    w = t[t.fold != "joint"].copy()
    raw = w[names].subtract(w.y, axis=0)
    error = raw.abs().groupby(w.key).mean()
    s = error.mean()
    draws = np.random.default_rng(20261221).multinomial(
        len(error), np.full(len(error), 1 / len(error)), size=10000
    )
    change = error.subtract(error[main], axis=0) * -1
    pct = np.quantile(draws @ change.to_numpy() / len(error), [0.025, 0.975], axis=0)
    summary = pd.DataFrame(
        {
            "trials": len(w),
            "drugs": len(error),
            "method": s.index,
            "mae": s.to_numpy(),
            "bias": raw.groupby(w.key).mean().mean().to_numpy(),
            "change": change.mean().to_numpy(),
            "lo": pct[0],
            "hi": pct[1],
            "won": (change < 0).sum().to_numpy(),
            "tied": (change == 0).sum().to_numpy(),
        }
    )
    comp = s.loc[SIMPLE].idxmin()
    beats = bool(
        s[main] < 0.9 * s[comp]
        and s[main] < s[OLD]
        and summary.set_index("method").at[comp, "hi"] < 0
        and all(s[main + "_" + str(k)] < s[comp] for k in SEEDS)
        and s.get(control, -1) > s[main]
    )
    seed_gap = (w[main + "_22"] - w[main + "_251"]).abs().mean()
    return (
        summary,
        error,
        {
            "mae": s[main],
            "original": s[OLD],
            "reference": comp,
            "reference_mae": s[comp],
            "meets_gate": beats,
            "seed_gap": seed_gap,
        },
    )


def learning(t):
    d = pd.concat(
        [t.assign(stage=t.step.astype(str)), t[t.selected].assign(stage="selected")],
        ignore_index=True,
    )
    d["scope"] = np.where(d.fold == "joint", "joint", d["size"])
    d["collapsed"] = np.minimum(d.draw_sd_x, d.draw_sd_y) < 0.1
    d["rho_error"] = (
        d.draw_rho - np.where(d.method.isin(["broken", "unpaired"]), 0, d.rho)
    ).abs()
    return (
        d.groupby(["scope", "method", "stage"], sort=False)
        .agg(
            fits=("step", "size"),
            collapsed=("collapsed", "sum"),
            mean_step=("step", "mean"),
            mean_gap=("distance", "mean"),
            x_sd=("draw_sd_x", "mean"),
            y_sd=("draw_sd_y", "mean"),
            rho=("draw_rho", "mean"),
            rho_error=("rho_error", "mean"),
        )
        .reset_index()
    )


def run(check):
    x, f, d = r.frozen()
    s = read(OUT / "all_predictions.csv").astype({"fold": str})
    t, names = table(s[s["size"] == "full"], f, d, "full")
    e.full_coverage(t[t.fold != "joint"], x)
    summary, error, detail = evaluate(t, names)
    first = read(OUT / "trials.csv").set_index("trial")
    w = t[t.fold != "joint"].set_index("trial").loc[first.index]
    np.testing.assert_allclose(
        w[[*SIMPLE, OLD, "y"]], first[[*SIMPLE, OLD, "y"]], rtol=1e-12, atol=1e-14
    )
    out = {
        "predictions": t,
        "errors": summary.assign(scope="full"),
        "by_drug": error.reset_index(),
        "learning": learning(d),
    }
    detail["receipt"] = stamp(OUT / "repair.json")
    small = read(OUT / "refitted.csv").astype({"fold": str})
    reduced, cols = table(small, f, d, "removed")
    m, _, info = evaluate(reduced, cols)
    del info["meets_gate"]
    detail["removed"] = info
    out["refitted"] = reduced
    out["errors"] = pd.concat(
        [out["errors"], m.assign(scope="removed")], ignore_index=True
    )
    for label, v in out.items():
        publish(OUT / ("repair_" + label + ".csv"), v, check)
    publish(OUT / "repair_score.json", detail, check)
    print(detail)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
