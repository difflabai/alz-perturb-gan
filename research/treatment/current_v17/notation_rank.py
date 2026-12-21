"""Change just the notation. Estimate changes to one drug or to a complete fixed roster."""

import argparse
import json
from itertools import combinations

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import notation_infer as inf
    import second_gene_rank as old
    from notation_infer import HERE, P, f, publish, read, stamp
require_local(inf, old, f)
D = f.D
VERSIONS = {
    "original": (0,),
    "A": (1,),
    "B": (2,),
    "all": (0, 1, 2),
    "without_B": (0, 1),
    "without_A": (0, 2),
    "without_original": (1, 2),
}
NAMES = {
    "original": "Canonical",
    "A": "Rewrite A",
    "B": "Rewrite B",
    "all": "Mean of three",
    "without_B": "Canonical and A",
    "without_A": "Canonical and B",
    "without_original": "A and B",
    "worst": "Worst rank",
}
BASE = ["original", "A", "B"]
MAIN = "balanced_generated"
FILES = ["order.csv", "methods.csv", "movement.csv", "swaps.csv"]
LOCK = P / "lock.json"


def folder(panel):
    return HERE.parents[1] / "rounds" / ("2026-12-21-notation-" + panel)


def unpack(x, keys, tissue, values, extra):
    base = x[x.version == "original"]
    parents = ["blank", *base.parent]
    expanded = [values]
    for version in BASE[1:]:
        select = [0]
        for r in x[x.version == version].itertuples():
            tag = r.parent + "_" + version
            if tag not in keys and r.distinct == 2 and version == "B":
                tag = r.parent + "_A"
            select.append(keys.index(tag))
        if len(select) != len(parents) or len(set(select)) != len(select):
            raise ValueError("Missing compound")
        expanded.append({s: extra[s][select] for s in f.STATES})
    out = {}
    for name, indices in VERSIONS.items():
        arrays = {
            s: np.mean([expanded[i][s] for i in indices], axis=0) for s in f.STATES
        }
        for s in f.STATES:
            np.testing.assert_allclose(arrays[s][0], values[s][0], atol=1.0e-14, rtol=0)
            arrays[s][0] = values[s][0]
        out[name] = old.scores(parents, tissue, arrays)
    return out


def single(o, q):
    # Other molecules stay at their original scores. Resolve ties by parent key.
    if not o.index.equals(q.index) or not o.index.is_unique:
        raise ValueError("Unaligned scores")
    v = np.array(o.index)
    z = o.to_numpy()
    y = q.to_numpy()
    if not np.isfinite([z, y]).all():
        raise ValueError("Undefined scores")
    ahead = (z[:, None] > y) | ((z[:, None] == y) & (v[:, None] < v))
    np.fill_diagonal(ahead, False)
    return 1 + ahead.sum(axis=0)


def measured(t, x):
    steps = []
    changes = []
    meta = x.pivot(index="parent", columns="version", values="field_tokens")
    aliases = x.drop_duplicates("parent").set_index("parent").distinct
    for (panel, method), g in t[t.rule != "enrolled"].groupby(["panel", "rule"]):
        frames = {
            name: q.set_index("parent", verify_integrity=True).sort_index()
            for name, q in g.groupby("version")
        }
        unit = frames["original"]
        k = int(unit.picked.sum())
        v = unit[["drug", "trial"]].copy()
        v["panel"] = panel
        v["rule"] = method
        v["distinct"] = aliases.loc[v.index]
        a = meta.loc[v.index, BASE]
        v["matched"] = a.nunique(axis=1) == 1
        v["slots"] = k
        for name, q in frames.items():
            v[name] = q["rank"]
            if name in BASE:
                v[name + "_tokens"] = meta.loc[v.index, name]
                v[name + "_alone"] = single(unit.score, q.score)
        np.testing.assert_array_equal(v.original, v.original_alone)
        v["range"] = v[BASE].max(axis=1) - v[BASE].min(axis=1)
        v["solo_range"] = v[[k + "_alone" for k in BASE]].max(axis=1) - v[
            [k + "_alone" for k in BASE]
        ].min(axis=1)
        v["stable"] = v[BASE].max(axis=1) <= k
        v["sometimes"] = v[BASE].min(axis=1) <= k
        v["pair_stable"] = (
            v[["without_A", "without_B", "without_original"]].max(axis=1) <= k
        )
        steps.append(v.reset_index())
        checks = [
            *combinations(BASE, 2),
            *combinations(["without_A", "without_B", "without_original"], 2),
            *[("original", u) for u in ["all", "worst", "without_original"]],
            ("A", "without_A"),
            ("B", "without_B"),
        ]
        for left, right in checks:
            if (left, right) == ("A", "B") and v.distinct.min() < 3:
                # Remove any unavailable rewrites and re-rank both lists.
                sel = v.index[v.distinct == 3]
            else:
                sel = v.index
            a, b = [frames[q].loc[sel].sort_values("rank") for q in (left, right)]
            x1 = a.index[:k]
            x2 = b.index[:k]
            delta = np.abs(a["rank"] - b["rank"])
            # Rank only the remaining entries on each side if needed.
            if len(sel) != len(v):
                delta = np.abs(a["rank"].rank() - b["rank"].rank())
            if len(sel) <= k:
                raise ValueError("Not enough drugs to compare choices")
            overlap = x1.intersection(x2)
            added = b.loc[x2.difference(x1), "drug"].tolist()
            lost = a.loc[x1.difference(x2), "drug"].tolist()
            same = (
                meta.loc[sel, left].eq(meta.loc[sel, right])
                if left in BASE and right in BASE
                else pd.Series(False, index=sel)
            )
            changes.append(
                {
                    "panel": panel,
                    "rule": method,
                    "left": left,
                    "right": right,
                    "n": len(a),
                    "slots": k,
                    "common": len(overlap),
                    "swapped": k - len(overlap),
                    "retained": "|".join(a.loc[overlap, "drug"]),
                    "added": "|".join(added),
                    "removed": "|".join(lost),
                    "largest": int(delta.max()),
                    "mean": float(delta.mean()),
                    "rho": a["rank"].corr(b["rank"], method="spearman"),
                    "length_matches": int(same.sum()),
                }
            )
    return pd.concat(steps, ignore_index=True), pd.DataFrame(changes)


def order(panel, t, prior, k, models, original):
    new = t[["parent", "trial", "drug"]].copy()
    labels = {}
    pairs = {}
    for version, m in models.items():
        z = m.set_index("parent").loc[new.parent]
        for state, title in old.TISSUE.items():
            for base in ("balanced", "positive", "negative", "adjusted"):
                rule = base + "_" + state
                key = rule + "_" + version
                labels[key] = title + " · " + old.RULES[base] + " · " + NAMES[version]
                pairs[key] = (rule, version)
                new[key] = z[rule].to_numpy()
    for state, title in old.TISSUE.items():
        for base in ("balanced", "positive", "negative", "adjusted"):
            rule = base + "_" + state
            key = rule + "_worst"
            a = new[[rule + "_" + q for q in BASE]]
            new[key] = -a.rank(ascending=False, method="max").max(axis=1)
            labels[key] = title + " · " + old.RULES[base] + " · " + NAMES["worst"]
            pairs[key] = (rule, "worst")
    if "enrolled" in prior:
        labels["enrolled"] = "Study size"
        new["enrolled"] = t.enrolled
        pairs["enrolled"] = ("enrolled", "fixed")
    a, b, picks = old.rank_panel(new, panel, labels, k)
    for frame in (a, b):
        frame["rule"] = frame.method.map(lambda s: pairs[s][0])
        frame["version"] = frame.method.map(lambda s: pairs[s][1])
    b["primary"] = b.method.eq(MAIN + "_all")
    for name, u in a[a.version.isin(["original", "fixed"])].groupby("rule"):
        q = original[(original.panel == panel) & (original.method == name)]
        if u.parent.tolist() != q.parent.tolist():
            raise ValueError("Canonical ranking changed")
        np.testing.assert_allclose(u.score, q.score, atol=5.0e-15, rtol=0)
    return a, b, picks


def receipt():
    paths = [
        inf.RECEIPT,
        f.P / "lock.json",
        HERE / "notation_rank.py",
        HERE / "second_gene_rank.py",
        *[P / u for u in FILES],
        *[folder(k) / file for k in old.TODAY for file in ["picks.json", "round.json"]],
    ]
    return {str(q.relative_to(HERE.parents[1])): stamp(q) for q in paths}


def frozen():
    if json.loads(LOCK.read_bytes()) != receipt():
        raise ValueError("Rank receipt changed")
    return [read(P / q) for q in FILES]


def run(check):
    v = inf.frozen()
    models = unpack(*v)
    original, _ = old.frozen()
    orders = []
    methods = []
    for panel, (t, prior, k) in old.check_original().items():
        a, b, picks = order(panel, t, prior, k, models, original)
        meta = json.loads((old.ROUNDS[panel] / "round.json").read_text())
        meta.update(
            title="Equivalent notation · " + meta["title"].split(" · ", 1)[-1],
            design="Sensitivity on existing outcomes. Same parents and budget. Three input strings are still one drug. The mean combines prediction vectors before scoring.",
            source="research/treatment/current_v17/NOTATION_PLAN.md",
        )
        publish(folder(panel) / "round.json", meta, check)
        publish(folder(panel) / "picks.json", picks, check)
        orders.append(a)
        methods.append(b)
    t = pd.concat(orders, ignore_index=True)
    movement, swaps = measured(t, v[0])
    for n, q in zip(
        FILES, [t, pd.concat(methods, ignore_index=True), movement, swaps], strict=True
    ):
        publish(P / n, q, check)
    publish(LOCK, receipt(), check)
    frozen()
    print(
        D, swaps[(swaps.rule == MAIN) & (swaps.panel == "daily")].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
