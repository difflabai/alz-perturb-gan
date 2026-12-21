"""Score the predeclared rankings on the common pool. Keep noncomparability explicit."""

import argparse
import sys

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import inverse_rank as r
    from calibration_core import SEED
    from inverse_rank import (
        BASE,
        CHEM,
        FWD,
        HERE,
        LABDIR,
        MIX,
        NN,
        REV,
        ROOT,
        ROUND,
        D,
        P,
        emit,
        read,
        stamp,
    )
with local_imports():
    sys.path.insert(0, str(ROOT.parents[1]))
    from research import score as common
require_local(r)
if common.Path(common.__file__).resolve() != ROOT.parent / "score.py":
    raise ValueError("Wrong scorer")
BENCH = [FWD, REV, CHEM, NN, r.label("direct", MIX), r.label("projected", MIX)]
SOURCE = [
    LABDIR / "outcomes.csv",
    HERE / "calibration/labels.csv",
    ROUND / "2026-12-20-everyday-structure/outcomes.csv",
    ROOT / "repurpose/assays.csv",
    HERE / "everyday/results.csv",
]
STATUS = {"pass": True, "fail": False, "unknown": None}


def coverage(z):
    lab = read(SOURCE[0])
    missing = lab[~lab.id.isin(z.loc[z.panel.eq("lab"), "id"])].copy()
    missed = missing[missing.outcome.ne("fail")].copy()
    allids = r.read(LABDIR / "compounds.csv").query("test")
    if (
        not np.array_equal(lab.key, allids.key)
        or not lab.key.is_unique
        or lab.flag.dtype != bool
    ):
        raise ValueError("Changed lab compounds")
    q = lab[lab.id.isin(z.loc[z.panel.eq("lab"), "id"])].copy()
    flags = q[
        [
            "id",
            "key",
            "family",
            "outcome",
            "flag",
            "strict",
            "exposure",
            "earlier",
            "status",
            "free_peak_max_uM",
            "um",
            "listed",
        ]
    ]
    tab = read(SOURCE[1])
    data = []
    for panel, rows in z.groupby("panel"):
        if panel == "library":
            continue
        if panel in ("lab", "near"):
            table = rows.merge(
                flags, on=["id", "key", "family"], how="left", validate="m:1"
            )
        else:
            labels = tab if panel == "rna" else read(SOURCE[2])
            table = rows.merge(
                labels[["id", "outcome"]], on="id", how="left", validate="m:1"
            )
        if not table.outcome.isin(STATUS).all():
            raise ValueError("Outcome missing")
        data.append(table)
    return pd.concat(data, ignore_index=True), missed


def review(z):
    book = z[z.panel.eq("library")].copy()
    pivot = book.pivot(index="id", columns="method", values="rank")
    review = read(SOURCE[3]).rename(columns={"key": "id", "inchikey": "key"})
    cols = [
        "id",
        "name",
        "key",
        "role",
        "stage",
        "listing",
        "status",
        "unbound",
        "pair_growth",
        "target_call",
        "lower_call",
        "two_doses",
        "two_times",
        "exposure",
    ]
    ref = book[book.method.eq(REV)][["id", "key", "name"]].merge(
        review[cols], on=["id", "key", "name"], how="left", validate="1:1"
    )
    if ref.role.isna().any():
        raise ValueError("Previous material not found")
    return ref.join(pivot, on="id", validate="1:1").sort_values(REV)


def summary(g, k):
    label = g.outcome.eq("pass")
    keep = g["rank"].le(k)
    a = g[keep]
    flags = g.flag.notna().all()
    hits = a.outcome.eq("pass")
    rank = g.loc[label, "rank"]
    return {
        "count": len(g),
        "positives": int(label.sum()),
        "pool_unknown": int(g.outcome.eq("unknown").sum()),
        "slots": len(a),
        "hits": int(hits.sum()),
        "families": a.loc[hits, "family"].nunique(),
        "unknown": int(a.outcome.eq("unknown").sum()),
        "adverse": int(a.flag.sum()) if flags else None,
        "rank_first": int(rank.min()) if len(rank) else None,
        "tie_size": int(a.tied.max()) if k == 5 else None,
        "material": int(a.strict.sum()) if flags else None,
        "parents": a.key.nunique(),
    }


def compare(x, y):
    # For fixed picks, draw one weight per family, retaining both methods in a paired draw.
    cols = ["id", "outcome", "family", "block"]
    t = x[cols].merge(y[cols], on=cols, how="outer", indicator=True, validate="1:1")
    if not t.id.is_unique or len(x) != len(y):
        raise ValueError("Different identities")
    rng = np.random.default_rng(SEED)
    fam, ids = np.unique(t.family, return_inverse=True)
    w = rng.exponential(size=(10000, len(fam)))[:, ids]
    left = t._merge.eq("left_only")
    right = t._merge.eq("right_only")
    h = t.outcome.eq("pass")
    u = t.outcome.eq("unknown")
    delta = (left & h).astype(float) - (right & h).astype(float)
    low = delta - (right & u)
    high = delta + (left & u)
    n = len(t)
    draws = w @ delta.to_numpy() / w.sum(1) * n
    lower, upper = np.quantile(draws, [0.025, 0.975])
    return {
        "shared": (~(left | right)).sum(),
        "main_only_hits": (left & h).sum(),
        "other_only_hits": (right & h).sum(),
        "gain": int(delta.sum()),
        "worst": int(low.sum()),
        "best": int(high.sum()),
        "lower": lower,
        "upper": upper,
    }


def grades(t):
    rows = []
    contrasts = []
    for (tag, frac), group in t.groupby(["panel", "fraction"]):
        sizes = (
            [5, 10]
            if tag in ["lab", "near"]
            else [5 if tag == "rna" else int(group[group.method.eq(MIX)].chosen.sum())]
        )
        for k in sizes:
            main = group[group.method.eq(MIX) & group["rank"].le(k)]
            for method, g in group.groupby("method"):
                part = {"panel": tag, "fraction": frac, "method": method, "k": k}
                if not g.id.is_unique or len(set(g.id)) != group.id.nunique():
                    raise ValueError("Unequal input pool")
                for _, b in g.groupby("block"):
                    if sorted(b["rank"]) != list(range(1, len(b) + 1)):
                        raise ValueError("Rank missing")
                rows.append(dict(**part, **summary(g, k)))
                if frac == 1:
                    contrasts.append(dict(**part, **compare(main, g[g["rank"].le(k)])))
    return pd.DataFrame(rows), pd.DataFrame(contrasts)


def gate(results, changes):
    s = results[
        (results.panel == "lab") & results.fraction.eq(1) & results.k.eq(5)
    ].set_index("method", verify_integrity=True)
    g = changes[(changes.panel == "lab") & changes.k.eq(5)].set_index(
        "method", verify_integrity=True
    )
    a = s.loc[MIX]
    wins = {}
    for other in BENCH:
        b = s.loc[other]
        row = g.loc[other]
        wins[other] = bool(
            (row.worst >= 2)
            and (a.families >= b.families)
            and (a.adverse <= b.adverse)
            and (row.lower > 0)
        )
    earlier = changes[
        changes.panel.eq("near") & changes.k.eq(5) & changes.method.eq(BASE)
    ]
    wins["near"] = bool(earlier.gain.item() >= 0)
    return {"criteria": wins, "repeat": all(wins.values())}


def run(check):
    t = r.frozen()
    final, missed = coverage(t)
    results, changes = grades(final)
    gate_result = gate(results, changes)
    library = review(t)
    wanted = final.chosen | ((final["rank"] <= 10) & final.panel.isin(["lab", "near"]))
    outputs = {
        "results.csv": results,
        "paired.csv": changes,
        "missing.csv": missed,
        "review.csv": library,
        "graded.csv.gz": final[wanted],
        "decision.json": gate_result,
    }
    files = [r.LOCK, HERE / "inverse_eval.py", ROOT.parent / "score.py", *SOURCE]
    for panel in r.ROUNDS:
        outcome = r.path(panel) / "outcomes.csv"
        labels = (
            final.loc[final.panel.eq(panel), ["id", "outcome"]]
            .drop_duplicates()
            .sort_values("id")
        )
        if not labels.id.is_unique:
            raise ValueError("Conflicting outcomes")
        emit(outcome, labels, check)
        files.append(outcome)
        tab = results[
            (results.panel == panel) & results.fraction.eq(1) & results.k.le(5)
        ].set_index("method", verify_integrity=True)
        for item in common.score(r.picks(final, panel), common.read_outcomes(outcome)):
            v = tab.loc[item["method"]]
            if (v.slots, v.hits, v.unknown) != (
                item["budget"],
                item["hits"],
                item["unresolved"],
            ):
                raise ValueError("Shared grading failed")
    for key, data in outputs.items():
        dest = P / key
        emit(dest, data, check)
        files.append(dest)
    emit(
        P / "evaluation.json",
        {str(k.relative_to(ROOT.parent)): stamp(k) for k in files},
        check,
    )
    print(D, gate_result)
    print(
        results[
            results.method.isin([MIX, REV, FWD, CHEM, BASE, r.ENR])
            & results.k.le(5)
            & results.fraction.eq(1)
        ][["panel", "method", "hits", "unknown", "rank_first", "adverse"]].to_string(
            index=False
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
