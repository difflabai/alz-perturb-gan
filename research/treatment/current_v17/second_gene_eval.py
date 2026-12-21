"""Pair predictions for the same drugs, outcomes and missing slots on two old panels."""

import argparse
import json

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import second_gene_rank as r
    from second_gene_rank import HERE, OUT, D, P, publish, read, stamp
with local_imports():
    import everyday_compare as ec
with local_imports():
    import multi_score as mc
with local_imports():
    import recovery as rc
require_local(r, ec, mc, rc)
RESULTS = ("pass", "fail", "unknown")
DIR = mc.OUT
COHORT = {"daily": OUT / "results.csv", "primary": DIR / "trials.csv"}


def daily():
    t = rc.frozen()
    t = t[t.selected]
    a = read(OUT / "scores.csv")[["parent", "trial"]].merge(
        t, validate="1:1", on=["trial", "parent"]
    )
    harm = rc.read(OUT / "harms.csv")
    a = a.merge(
        harm[
            [
                "trial",
                "safety_review",
                "missing_safety",
                "warning",
                "deaths_per_100",
                "serious_per_100",
            ]
        ],
        validate="1:1",
        on="trial",
    )
    links = read(OUT / "dependence.csv").groupby("parent").target.agg(set)
    a["targets"] = [links.get(i, set()) for i in a.parent]
    return a


def primary():
    tab = read(DIR / "trials.csv")
    t = mc.combined(tab[tab.status.eq("rank")], read(DIR / "molecules.csv"))
    t["targets"] = [
        set(i.split("|")) - {""} if isinstance(i, str) else set() for i in t.genes
    ]
    return t


def inputs(panel, n, base):
    earlier = read(base / "outcomes.csv")
    t = (
        {"daily": daily, "primary": primary}[panel]()
        .set_index("parent", verify_integrity=True)
        .sort_index()
    )
    if (
        len(t) != n
        or not t.trial.is_unique
        or t.trial.isna().any()
        or set(t.outcome) - set(RESULTS)
        or len(earlier) != n
        or not earlier.id.is_unique
        or earlier.set_index("id").outcome.sort_index().to_dict() != t.outcome.to_dict()
    ):
        raise ValueError("Source labels changed")
    return t, earlier


def envelope(delta, y, u, bootstrap=None):
    minimum, maximum = ec.bounds(delta, y, u)
    if bootstrap is None:
        low, high = np.nan, np.nan
    else:
        low, high = np.quantile(bootstrap @ (delta * y), [0.025, 0.975])
    return {
        "observed": delta @ y,
        "minimum": minimum,
        "maximum": maximum,
        "boot_low": low,
        "boot_high": high,
    }


def compare(a, b, draws):
    y = a.outcome.eq("pass").to_numpy(int)
    u = a.outcome.eq("unknown").to_numpy(bool)
    if (
        not a.parent.equals(b.parent)
        or not a.outcome.equals(b.outcome)
        or not a.trial.equals(b.trial)
        or a.picked.sum() != b.picked.sum()
    ):
        raise ValueError("Not paired")
    d = a.picked.to_numpy(int) - b.picked.to_numpy(int)
    w = (a.share - b.share).to_numpy()
    info = envelope(d, y, u, draws)
    share = envelope(w, y, u)
    return dict(
        overlap=(a.picked & b.picked).sum(),
        **info,
        share_diff=share["observed"],
        share_low=share["minimum"],
        share_high=share["maximum"],
        added="|".join(a.drug[d > 0]),
        removed="|".join(a.drug[d < 0]),
    )


def labels(t, g, k):
    q = g.sort_values(["score", "parent"], ascending=[False, True]).reset_index(
        drop=True
    )
    if (
        not q["rank"].eq(np.arange(1, len(t) + 1)).all()
        or not q.picked.eq(q["rank"] <= k).all()
        or not q.parent.is_unique
        or set(q.parent) != set(t.index)
        or t.trial.loc[q.parent].tolist() != q.trial.to_list()
    ):
        raise ValueError("Wrong ranking")
    q["share"] = ec.budget(q.score.to_numpy(float), k)
    fields = ["outcome"] + [
        v
        for v in [
            "larger",
            "safety_review",
            "missing_safety",
            "deaths_per_100",
            "serious_per_100",
            "warning",
        ]
        if v in t
    ]
    q = q.join(t[fields], on="parent", validate="1:1")
    if q.outcome.isna().any():
        raise ValueError("Lost outcome")
    return q


def method_summary(q, panel, key, groups):
    sel = q[q.picked]
    y = q.outcome.eq("pass").to_numpy(int)
    u = q.outcome.eq("unknown").to_numpy(bool)
    a = ec.precision(q.score[~u].to_numpy(), y[~u])
    mark = sel.outcome.eq("pass")
    stats = {
        "panel": panel,
        "method": key,
        "n": len(q),
        "groups": groups,
        "k": len(sel),
        "positive": y.sum(),
        "negative": len(q) - y.sum() - u.sum(),
        "unknown": u.sum(),
        "hits": mark.sum(),
        "miss": sel.outcome.eq("fail").sum(),
        "unresolved": sel.outcome.eq("unknown").sum(),
        "fractional": q.share @ y,
        "fractional_open": q.share @ u,
        "ap": a,
        "picks": "|".join(sel.drug),
    }
    if panel == "daily":
        stats.update(
            large=(mark & sel.larger.eq("yes")).sum(),
            safety_flags=sel.safety_review.notna().sum(),
            safety_missing=sel.missing_safety.notna().sum(),
        )
    if panel == "primary":
        yy = q.outcome.map(mc.OUTCOMES).to_numpy()
        h, w = mc.allocate(q.score, q.parent, len(sel))
        np.testing.assert_array_equal(h, q.picked.to_numpy(int))
        np.testing.assert_array_equal(w, q.share.to_numpy())
        np.testing.assert_allclose(a, mc.average(yy, q.score), equal_nan=True)
    return stats


def old_checks(summary, a):
    expected = rc.read(OUT / "comparison.csv")
    expected = expected[
        expected.panel.eq("structure") & expected.subset.eq("all")
    ].set_index("method")
    daily = summary[summary.panel.eq("daily")].set_index("method").loc[expected.index]
    for k in (
        "hits",
        "miss",
        "unresolved",
        "ap",
        "picks",
        "larger_hits",
        "expected_tied",
        "families",
    ):
        v = daily[
            {
                "larger_hits": "large",
                "expected_tied": "fractional",
                "families": "groups",
            }.get(k, k)
        ]
        if k == "picks":
            if not expected[k].equals(v):
                raise ValueError("Old order mismatch")
        else:
            np.testing.assert_allclose(
                v.to_numpy(float),
                expected[k].to_numpy(float),
                equal_nan=True,
                atol=1e-12,
                rtol=0,
            )
    records = read(DIR / "credits.csv")
    rec = records[records.panel.eq("molecule")]
    for k, rows in rec.groupby("method"):
        x = (
            a[(a.panel == "primary") & (a.method == k)]
            .set_index("parent")
            .loc[rows.parent]
        )
        np.testing.assert_array_equal(x.outcome.to_numpy(), rows.outcome.to_numpy())
        np.testing.assert_array_equal(x.picked.to_numpy(int), rows.selected.to_numpy())
        np.testing.assert_allclose(x.share, rows.tie_weight)


def decision(summary, pairs, model, required):
    score = summary.set_index("method", verify_integrity=True)
    win = score.loc[model]
    if not required or model in required or not set(required) <= set(score.index):
        raise ValueError("Comparator roster")
    if len(set(required)) != len(required):
        raise ValueError("Repeated method")
    rivals = score.loc[required]
    diffs = pairs.set_index("against").loc[required]
    lim = float(diffs.minimum.min())
    low = float(diffs.boot_low.min())
    return {
        "positive": int(win.positive),
        "negative": int(win.negative),
        "methods": len(required),
        "hits": int(win.hits),
        "best": int(rivals.hits.max()),
        "smallest_gain": lim,
        "smallest_boot": low,
        "higher_credit": bool((win.fractional > rivals.fractional).all()),
        "higher_precision": bool((win.ap > rivals.ap).all()),
        "proceed": bool(
            win.positive >= 5
            and win.negative >= 5
            and lim >= 2
            and low > 0
            and (win.fractional > rivals.fractional).all()
            and (win.ap > rivals.ap).all()
        ),
    }


def evaluate(ranks, methods, main, required, where, check):
    audits = []
    comparisons = []
    tag = []
    sources = {}
    for i, (panel, base) in enumerate(r.TODAY.items()):
        t, earlier = inputs(panel, r.NPANEL[i], base)
        folder = where[panel]
        picks = json.loads((folder / "picks.json").read_bytes())
        publish(folder / "outcomes.csv", earlier, check)
        arms = methods[methods.panel.eq(panel)]
        if (
            not arms.method.is_unique
            or set(arms.name) != set(picks)
            or arms.k.nunique() != 1
            or arms.loc[arms.primary, "method"].tolist() != [main]
        ):
            raise ValueError("Methods differ")
        families = ec.families(t.targets)
        draws = ec.draws(families) if panel == "daily" else None
        rows = {}
        data = ranks[ranks.panel.eq(panel)]
        if len(data) != len(arms) * len(t):
            raise ValueError("Unbalanced panel")
        for rule in arms.itertuples():
            key = rule.method
            q = labels(t, data[data.method.eq(key)], int(rule.k))
            if q.parent[q.picked].tolist() != picks[rule.name]:
                raise ValueError("Different picks")
            q["group"] = pd.Series(families, index=t.index).loc[q.parent].values
            tag.append(q)
            audits.append(method_summary(q, panel, key, len(np.unique(families))))
            rows[key] = q.sort_values("parent").reset_index(drop=True)
        for key, other in rows.items():
            if key == main:
                continue
            diff = compare(rows[main], other, draws)
            comparisons.append(
                dict(
                    panel=panel,
                    method=main,
                    against=key,
                    required=panel == "daily" and key in required,
                    **diff,
                )
            )
            if panel == "primary":
                m = rows[main]
                expected = mc.limits(
                    m.outcome.map(mc.OUTCOMES).to_numpy(),
                    m.picked.to_numpy(int),
                    other.picked.to_numpy(int),
                )
                np.testing.assert_array_equal(
                    [diff["minimum"], diff["maximum"]], expected
                )
        for file in [base / "outcomes.csv", COHORT[panel], folder / "picks.json"]:
            sources[str(file.relative_to(HERE.parents[1]))] = stamp(file)
    for file in [
        OUT / "dependence.csv",
        OUT / "harms.csv",
        OUT / "comparison.csv",
        DIR / "molecules.csv",
        DIR / "credits.csv",
    ]:
        sources[str(file.relative_to(HERE.parents[1]))] = stamp(file)
    full = pd.concat(tag, ignore_index=True)
    summary = pd.DataFrame(audits)
    paired = pd.DataFrame(comparisons)
    old_checks(summary, full)
    verdict = decision(
        summary[summary.panel.eq("daily")],
        paired[paired.panel.eq("daily")],
        main,
        required,
    )
    return {
        "summary.csv": summary,
        "paired.csv": paired,
        "graded.csv.gz": full,
        "picks.csv": full[full.picked],
        "decision.json": verdict,
        "sources.json": sources,
    }


def run(check):
    ranks, methods = r.frozen()
    before = methods.loc[
        methods.panel.eq("daily") & methods.source.eq("prior"), "method"
    ].to_list()
    out = evaluate(
        ranks,
        methods,
        r.MAIN,
        before + ["balanced_direct", "balanced_projected"],
        r.ROUNDS,
        check,
    )
    for k, v in out.items():
        publish(P / k, v, check)
    print(D, out["decision.json"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
