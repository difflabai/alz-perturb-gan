"""Evaluate two separate five-drug lists, retaining missing and discordant conditions."""

import argparse
import json
import sys

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import synapse_rank as r
    from synapse_rank import (
        BAS,
        GREE,
        HERE,
        MAIN,
        METHODS,
        ROOT,
        ROUNDS,
        K,
        P,
        publish,
        stamp,
    )
with local_imports():
    import second_gene_eval as ev
    import synapse_read as lab
with local_imports():
    sys.path.insert(0, str(ROOT))
    from research import score as shared
require_local(lab, r, ev, ev.ec)
SEED = 21122026
N = 5000
MUST = ["chemistry", "mix_balanced_direct"]
INPUTS = [
    *lab.INPUTS,
    r.CHECK,
    HERE / "synapse_eval.py",
    HERE / "second_gene_eval.py",
    HERE / "everyday_compare.py",
    ROOT / "research/score.py",
]
LAB = ["structure", "doses", "thresholds", "injury", "plates", "overlap"]
FILES = [
    P / (k + ".csv.gz")
    for k in [
        *LAB,
        "evaluated",
        "summary",
        "differences",
        "decision",
        "reported",
        "coverage",
    ]
]


def draws(families):
    names, groups = np.unique(families, return_inverse=True)
    if len(names) < 2 or "" in names:
        raise ValueError("Missing family")
    n = len(names)
    return np.random.default_rng(SEED).multinomial(n, np.full(n, 1 / n), N)[:, groups]


def aligned(records, observations):
    q = records.sort_values(["score", "inchikey"], ascending=[False, True]).reset_index(
        drop=True
    )
    if (
        len(q) != len(observations)
        or set(q.key) != set(observations.index)
        or not q.key.is_unique
        or not q["rank"].eq(np.arange(1, len(q) + 1)).all()
        or not q.picked.eq(q["rank"] <= K).all()
    ):
        raise ValueError("Changed ranking or comparison set")
    w = ev.ec.budget(q.score.to_numpy(float), K)
    np.testing.assert_allclose(q.share, w, atol=1e-12, rtol=0)
    joined = q.join(observations, on="key", validate="1:1")
    if not joined.outcome.isin(["pass", "fail", "unknown"]).all():
        raise ValueError("Missing decision")
    # The common evaluator checks both identities. Condition labels are unique within a study.
    return joined.assign(parent=q.key, trial=joined.label, drug=joined.label)


def subset(q, which):
    if which == "all":
        return q
    z = q.loc[q[which]].copy()
    if len(z) < K:
        raise ValueError("Fewer than five")
    z["original_rank"] = z["rank"]
    z["rank"] = np.arange(1, len(z) + 1)
    z["picked"] = z["rank"] <= K
    z["share"] = ev.ec.budget(z.score.to_numpy(), K)
    return z


def views(q, source):
    yield "main", q
    if source == BAS:
        for k in ["double", "triple"]:
            yield k, q.assign(outcome=q[k])
    else:
        yield "plate_robust", q.assign(outcome=q.plate_robust)
    yield "reported", subset(q, "reported")
    yield "resolved", subset(q.assign(resolved=q.outcome.ne("unknown")), "resolved")


def scores(q, source, key):
    sel = q[q.picked]
    n = q.family.nunique()
    stats = ev.method_summary(q, source, key, n)
    if len(sel) != K or stats["hits"] + stats["unresolved"] + stats["miss"] != K:
        raise ValueError("Unequal slots")
    stats["lowest"] = stats["hits"]
    stats["highest"] = stats["hits"] + stats["unresolved"]
    stats["families_picked"] = sel.family.nunique()
    stats["hit_families"] = sel.loc[sel.outcome == "pass", "family"].nunique()
    return stats


def decision(source, t, p):
    x = t.set_index("method", verify_integrity=True).loc[MAIN]
    z = p.set_index("versus", verify_integrity=True).loc[MUST]
    enough = bool(x.positive >= 5 and x.negative >= 5)
    gain = bool(z.minimum.min() >= 2 and z.boot_low.min() > 0)
    return {
        "source": source,
        "positive": x.positive,
        "negative": x.negative,
        "unknown": x.unknown,
        "smallest_gain": z.minimum.min(),
        "weakest_lower": z.boot_low.min(),
        "enough": enough,
        "gain": gain,
        "passes_study": bool(enough and gain),
        "advance_structure": bool(source == BAS and enough and gain),
    }


def evaluate(t, main):
    results = []
    metrics = []
    pairs = []
    chosen = []
    decisions = []
    cols = ["source", "training", "pool"]
    for (source, size, pool), g in t.groupby(cols):
        args = {"source": source, "training": size, "pool": pool}
        keep = main[source]
        if pool == "strict" and source == GREE:
            keep = keep[~keep.label.str.casefold().isin(r.EXCEPTIONS)]
        elif pool != "all":
            raise ValueError("Unregistered pool")
        if set(g.method) != set(METHODS):
            raise ValueError("Missing ranking")
        rules = {}
        for tag, rows in g.groupby("method"):
            q = aligned(rows, keep)
            results.append(q.drop(columns=["parent", "trial", "drug"]))
            for view, x in views(q, source):
                rules.setdefault(view, {})[tag] = x
                if view in ("reported", "resolved"):
                    chosen.append(
                        x.loc[
                            x.picked,
                            [
                                "source",
                                "pool",
                                "training",
                                "method",
                                "key",
                                "label",
                                "outcome",
                                "original_rank",
                                "rank",
                                "share",
                            ],
                        ].assign(view=view)
                    )
        for view, variants in rules.items():
            primary = variants[MAIN].sort_values("key").reset_index(drop=True)
            dd = draws(primary.family.to_numpy())
            a = []
            b = []
            for tag, q in variants.items():
                a.append(dict(**args, view=view, **scores(q, source, tag)))
                if tag == MAIN:
                    continue
                v = q.sort_values("key").reset_index(drop=True)
                if not primary.family.equals(v.family):
                    raise ValueError("Changed family")
                extra = ev.compare(primary, v, dd)
                b.append(dict(**args, view=view, versus=tag, **extra))
            if view == "main" and size == "full" and pool == "all":
                decisions.append(decision(source, pd.DataFrame(a), pd.DataFrame(b)))
            metrics.extend(a)
            pairs.extend(b)
    return [
        pd.concat(results, ignore_index=True),
        pd.DataFrame(metrics),
        pd.DataFrame(pairs),
        pd.DataFrame(decisions),
        pd.concat(chosen, ignore_index=True),
    ]


def coverage(tables):
    # Each named dose on its own, no borrowing across concentrations.
    b, d, _, _g, *_ = tables
    rows = []
    for dose, frame in d[d.primary].groupby("dose_um"):
        for c in ["double", "triple", "both"]:
            col = "outcome" if c == "both" else c
            vals = frame[col]
            info = {}
            if c != "both":
                part = b[b.primary & b.dose_uM.eq(dose) & b.culture.eq(c)]
                if len(part) != vals.ne("unknown").sum():
                    raise ValueError("Coverage mismatch")
                info = {
                    "negative_axon": int(part.negative_axon.sum()),
                    "negative_neurons": int(part.negative_neurons.sum())
                    if c == "double"
                    else np.nan,
                    "single_marker": int(part.single_marker.eq("pass").sum()),
                    "disagree": int(part.disagree.sum()),
                }
            rows.append(
                dict(
                    dose_um=dose,
                    culture=c,
                    eligible=len(vals),
                    hits=vals.eq("pass").sum(),
                    miss=vals.eq("fail").sum(),
                    unknown=vals.eq("unknown").sum(),
                    **info,
                )
            )
    return pd.DataFrame(rows)


def round_files():
    return [folder / "outcomes.csv" for folder in ROUNDS.values()]


def crosscheck(summary, main, check):
    for source, q in main.items():
        t = q.outcome.rename_axis("id").reset_index()
        dest = ROUNDS[source]
        publish(dest / "outcomes.csv", t, check)
        actual = shared.score(
            json.loads((dest / "picks.json").read_bytes()),
            shared.read_outcomes(dest / "outcomes.csv"),
        )
        target = summary[
            (summary.source == source)
            & (summary.view == "main")
            & (summary.training == "full")
            & (summary.pool == "all")
        ].set_index("method")
        reported = {r["method"]: r for r in actual}
        if set(reported) != set(METHODS.values()) or len(target) != len(METHODS):
            raise ValueError("Missing method")
        for method, row in target.iterrows():
            res = reported[METHODS[method]]
            if res["hits"] != row.hits or res["unresolved"] != row.unresolved:
                raise ValueError("Round mismatch")


def metadata():
    return {
        str(path.relative_to(ROOT)): stamp(path)
        for path in INPUTS + FILES + round_files()
    }


def run(check):
    _, t, _ = r.frozen()
    links, _ = lab.prep.frozen()
    main, tables = lab.labels(links)
    assessed = evaluate(t, main)
    crosscheck(assessed[1], main, check)
    for file, df in zip(FILES, [*tables, *assessed, coverage(tables)], strict=True):
        publish(file, df, check)
    publish(P / "evaluation.json", metadata(), check)
    print(assessed[3].to_string(index=False))
    q = assessed[1]
    print(
        q[
            q.method.isin([MAIN, *r.BASE])
            & (q.pool == "all")
            & (q.training == "full")
            & (q.view == "main")
        ][["source", "method", "hits", "unresolved", "ap", "picks"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
