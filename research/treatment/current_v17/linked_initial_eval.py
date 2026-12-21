"""Evaluate the isolated one-call change on matched drugs and seeds."""

import argparse

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_initial as fit
    import linked_repair_eval as score
    from linked_initial import OUT, SEEDS, a, publish, stamp
require_local(a, fit, score, score.e)
MAIN = "fixv17_3000"


def make_table(x, patched):
    _, models, old, base = a.locked()
    frame, names = score.e.forecasts(
        x, models[models["size"] == "full"], base[base["size"] == "full"]
    )
    ids = ["trial", "fold", "size"]
    names = [*score.SIMPLE]
    for arm in fit.SOURCES:
        for step in a.STEPS:
            prefix = arm + "_" + str(step)
            keep = [prefix] + [prefix + "_" + str(s) for s in SEEDS]
            v = patched[(patched.method == arm) & (patched.step == step)]
            p = v.pivot(index=ids, columns="seed", values="pred")
            if (
                len(p) != len(frame)
                or set(p.columns) != set(SEEDS)
                or p.isna().any().any()
            ):
                raise ValueError("Mismatched seed or trial")
            pred = p.rename(columns={s: "fix" + prefix + "_" + str(s) for s in SEEDS})
            pred["fix" + prefix] = p.mean(axis=1)
            frame = frame.merge(pred.reset_index(), on=ids, how="left", validate="1:1")
            names.extend(keep + ["fix" + s for s in keep])
    names.append("broken_3000")
    if frame[names].isna().any().any():
        raise ValueError("Missing outcome")
    score.e.full_coverage(frame[frame.fold != "joint"], x)
    return frame[[*score.e.ID, "x", "y", "outside", *names]], names, old


def changes(m, old):
    keys = [*fit.GROUP, "step"]
    fields = ["draw_sd_x", "draw_sd_y", "draw_rho", "draw_sha256"]
    s = old[(old["size"] == "full") & old.method.isin(fit.SOURCES)]
    out = m.merge(
        s[keys + fields],
        on=keys,
        suffixes=("", "_stock"),
        validate="1:1",
        how="outer",
        indicator=True,
    )
    if not out.pop("_merge").eq("both").all():
        raise ValueError("Missing stock run")
    out["ratio"] = out["var"] / out.oldvar
    out["new_draws"] = out.draw_sha256 != out.draw_sha256_stock
    out["collapse"] = out[["draw_sd_x", "draw_sd_y"]].min(axis=1) < 0.1
    out["collapse_stock"] = (
        out[["draw_sd_x_stock", "draw_sd_y_stock"]].min(axis=1) < 0.1
    )
    return out


def run(check):
    x, p, m = fit.frozen()
    t, names, old = make_table(x, p)
    summary, err, info = score.evaluate(t, names, MAIN, "broken_3000")
    info["receipt"] = stamp(OUT / "initial.json")
    delta = changes(m, old)
    comparisons = []
    for method in fit.SOURCES:
        for step in a.STEPS:
            code = method + "_" + str(step)
            diff, _, _ = score.evaluate(t, names, "fix" + code, "broken_3000")
            record = diff.set_index("method").loc[code]
            z = delta[
                (delta.step == step)
                & (delta.method == method)
                & (delta.fold != "joint")
            ]
            comparisons.append(
                {
                    "method": method,
                    "step": step,
                    "stock": record.mae,
                    "patched": err["fix" + code].mean(),
                    "change": record.change,
                    "lo": record.lo,
                    "hi": record.hi,
                    "won": int(record.won),
                    "tied": int(record.tied),
                    "fits": len(z),
                    "doubled": int(z.ratio.ge(2).sum()),
                    "halved": int(z.ratio.le(0.5).sum()),
                    "altered": int(z.new_draws.sum()),
                    "collapsed_stock": int(z.collapse_stock.sum()),
                    "collapsed": int(z.collapse.sum()),
                }
            )
    out = {
        "predictions": t,
        "errors": summary,
        "by_drug": err.reset_index(),
        "changes": delta,
        "paired": pd.DataFrame(comparisons),
    }

    for k, v in out.items():
        publish(OUT / ("initial_" + k + ".csv"), v, check)
    publish(OUT / "initial_score.json", info, check)
    print(info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
