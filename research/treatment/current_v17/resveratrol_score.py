"""Compare the four forms using the frozen signed scores and the same 51 reference drugs."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import resveratrol_infer as inference
    from resveratrol_infer import P, panel, publish
with local_imports():
    import second_gene_rank as model
    import synapse_rank as previous
require_local(inference, panel, previous, model)

METHODS = [q + "_" + s for q in ["balanced", "adjusted"] for s in model.TISSUE]
MAIN = "balanced_generated"
ORIGINAL = "original"
PARENT = "parent"


def reference():
    scores, orders, _ = previous.frozen()
    a = orders[
        (orders.source == previous.BAS)
        & (orders.pool == "all")
        & (orders.training == "full")
        & orders.method.isin(METHODS)
    ]
    r = a.pivot(index="key", columns="method", values="score")[METHODS].sort_index()
    if (
        r.shape != (52, 6)
        or "CHEMBL165" not in r.index
        or not np.isfinite(r).all().all()
    ):
        raise ValueError("Changed neuron panel")
    np.testing.assert_array_equal(
        r.values, scores.set_index("key").loc[r.index, METHODS].values
    )
    return r


def compare(panel_rows, out, r):
    baseline = r.loc["CHEMBL165"].to_numpy()
    x = panel_rows.merge(out[["key"] + METHODS], on="key", validate="1:1")
    if len(x) != len(out) or len(x) != 60 or not np.isfinite(x[METHODS]).all().all():
        raise ValueError("Incomplete predictions")
    np.testing.assert_allclose(
        x.set_index("key").loc["parent_model_original", METHODS].to_numpy(float),
        baseline,
        rtol=0,
        atol=1e-12,
    )
    ref = r.drop("CHEMBL165")
    t = x.melt(
        id_vars=["key", "form", "setting", "variant", "reported_um"],
        value_vars=METHODS,
        var_name="method",
        value_name="score",
    )
    t["tissue"] = t.method.str.split("_").str[-1]
    t["adjusted"] = t.method.str.startswith("adjusted")
    t["rank_min"] = [
        1 + int((ref[k] > s).sum()) if v != "conflict" else np.nan
        for k, s, v in zip(t.method, t.score, t.variant, strict=True)
    ]
    t["rank_max"] = [
        1 + int((ref[k] >= s).sum()) if v != "conflict" else np.nan
        for k, s, v in zip(t.method, t.score, t.variant, strict=True)
    ]
    base = (
        t[t.variant == ORIGINAL]
        .set_index(["method", "setting", "form"], verify_integrity=True)
        .score
    )
    t["vs_original"] = [
        s - base.loc[k, a, f]
        for s, k, a, f in zip(t.score, t.method, t.setting, t.form, strict=True)
    ]
    t["vs_1um"] = [
        s - base.loc[k, "model", f]
        for s, k, f in zip(t.score, t.method, t.form, strict=True)
    ]
    t["vs_parent_1um"] = t.score - t.method.map(r.loc["CHEMBL165"])
    return t


def checks(t):
    primary = t[t.setting.isin(panel.MAIN) & t.variant.isin(panel.VARIANTS)]
    w = primary.pivot(
        index=["setting", "method", "variant"], columns="form", values="score"
    )
    if (
        w.shape != (48, 4)
        or set(w) != set(panel.FORM)
        or not np.isfinite(w).all().all()
    ):
        raise ValueError("Missing a variant")
    rows = []
    for (setting, method), g in w.groupby(level=["setting", "method"]):
        m = g.droplevel([0, 1]).loc[panel.VARIANTS]
        deviation = m.sub(m.loc[ORIGINAL]).abs()
        max_change = float(deviation.to_numpy().max())
        which = np.unravel_index(deviation.to_numpy().argmax(), deviation.shape)
        for form in panel.FORM[1:]:
            delta = m[form] - m[PARENT]
            pair_change = deviation[[PARENT, form]].max().max()
            rows.append(
                {
                    "setting": setting,
                    "method": method,
                    "form": form,
                    "original": delta[ORIGINAL],
                    "neutral": delta["neutral"],
                    "equivalent": delta["equivalent"],
                    "zeros": delta["zeros"],
                    "min_gap": delta.min(),
                    "max_gap": delta.max(),
                    "ahead": (delta > 0).sum(),
                    "positive": (delta > 0).all(),
                    "largest_change": max_change,
                    "changed_form": m.columns[which[1]],
                    "changed_field": m.index[which[0]],
                    "pair_change": pair_change,
                    "exceeds": delta[ORIGINAL] > max_change,
                }
            )
    return pd.DataFrame(rows)


def decide(c):
    out = []
    for form, settings in [("3G", panel.MAIN), ("3S", ["10nM"])]:
        a = c[c.form.eq(form) & c.setting.isin(settings)]
        p = a[a.method.eq(MAIN)]
        if (
            len(a) != 6 * len(settings)
            or len(p) != len(settings)
            or a.duplicated(["method", "setting"]).any()
            or set(a.method) != set(METHODS)
        ):
            raise ValueError("Missing comparison")
        out.append(
            {
                "form": form,
                "checks": len(a) * 4,
                "ahead": a.ahead.sum(),
                "min_gap": a.min_gap.min(),
                "primary_ahead": (p.original > 0).sum(),
                "required": len(p),
                "primary_exceeds": p.exceeds.sum(),
                "prefer": bool(a.positive.all() and p.exceeds.all()),
            }
        )
    return pd.DataFrame(out)


def run(check):
    frame, keys, tissue, values = inference.frozen()
    out = model.scores(keys, tissue, values).rename(columns={"parent": "key"})
    t = compare(frame, out, reference())
    c = checks(t)
    d = decide(c)
    for name, table in [
        ("all_scores", out),
        ("panel_ranks", t[t.variant.ne("conflict")]),
        (
            "conflicts",
            t[t.variant.eq("conflict")].drop(columns=["rank_min", "rank_max"]),
        ),
        ("contrasts", c),
        ("decision", d),
    ]:
        publish(P / (name + ".csv"), table, check)
    print(d.to_string(index=False))
    print(c[c.method == MAIN].to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
