"""Open the common OP3 outcomes after locking both sets of rankings."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import hypergeom, spearmanr

import blood_bridge as br
import blood_choose as ch
import blood_data as bd
import blood_evaluate as be
import blood_lab as bl
import blood_second as bs
import context_data as cd

SCOPES = ("all", bs.NEAR, bs.EXACT, "proxy")
SEARCH_BASELINES = (*br.SIMPLE, *br.SINGLES, "local", "random")
FIRST = br.FULL
PICK = "picked"
SEED = 20261221
DRAWS = 5000


def paired(left, right, roster, repeats=DRAWS):
    """Bootstrap fixed lists by shared family, preserving overlaps and multiplicity."""
    if any(len(set(t)) != ch.N or len(t) != ch.N for t in (left, right)):
        raise ValueError("Different budget")
    keys = sorted(set(left) | set(right))
    t = roster.loc[keys, ["family", "passes"]]
    if t.isna().any().any() or not t.index.is_unique:
        raise ValueError("Missing family or response")
    groups = sorted(t.family.unique())
    weights = np.random.default_rng(SEED).multinomial(
        len(groups), [1 / len(groups)] * len(groups), size=repeats
    )
    ratios = []
    for arm in [left, right]:
        a = (
            t.loc[sorted(arm)]
            .groupby("family")
            .passes.agg(["sum", "size"])
            .reindex(groups, fill_value=0)
        )
        n = weights @ a["size"].to_numpy()
        y = weights @ a["sum"].to_numpy()
        ratios.append(np.divide(y, n, out=np.full(len(y), np.nan), where=n > 0))
    dist = ch.N * (ratios[0] - ratios[1])
    good = np.isfinite(dist)
    if not good.any():
        raise ValueError("No paired draws")
    low, high = np.percentile(dist[good], [2.5, 97.5])
    return {
        "low": low,
        "high": high,
        "empty": int((~good).sum()),
        "families": len(groups),
    }


def universe():
    f = pd.read_csv(
        bd.B / "assay.csv",
        keep_default_na=False,
        na_values=[""],
        float_precision="round_trip",
    )
    r = bs.load("exposure.csv").merge(
        bs.load("cohort.csv"), on=["inchikey", "drug", "eligible"], validate="1:1"
    )
    if len(r) != bs.NALL or not r.inchikey.is_unique:
        raise ValueError("Incompatible exposure table")
    r["passes_low"] = r.blood_estimate.eq("lower")
    r["passes_high"] = r.blood_estimate.isin(["lower", "upper_only"])
    f = f.merge(r, on=["drug", "inchikey", "roster", "in_range"], validate="m:1")
    if len(f) != bs.NALL * len(bl.VARIANTS) or set(f.panel) != set(bl.VARIANTS):
        raise ValueError("Changed assay coverage")
    f["hit_low"] = f.passes & f.passes_low
    f["hit_high"] = f.passes & f.passes_high
    return {
        k: v.set_index("inchikey", verify_integrity=True) for k, v in f.groupby("panel")
    }


def frozen_sets(orders):
    original = orders[orders.method.isin(ch.MAIN) & orders.eligible].copy()
    original["scope"] = "all"
    original["score"] = original.forecast
    keys = ["scope", "train", "method", "rank", PICK, "inchikey", "score"]
    return pd.concat([original[keys], br.frozen()[keys]], ignore_index=True)


def check_scope(g, methods, keep):
    if set(g.method) != set(methods):
        raise ValueError("Missing list")
    result = {}
    for name, s in g.groupby("method"):
        ranked = s.sort_values("rank")
        np.testing.assert_array_equal(ranked["rank"], np.arange(len(keep)) + 1)
        if set(ranked.inchikey) != set(keep) or ranked.inchikey.duplicated().any():
            raise ValueError("Different drugs")
        if not ranked.picked.eq(ranked["rank"].le(ch.N)).all():
            raise ValueError("Changed choice")
        result[name] = list(ranked.inchikey[: ch.N])
    return result


def gate(scope, table, transfer):
    # Use the strongest relevant comparison. Each retained proposal must also
    # clear the search bar separately for an average to count as a search win.
    t = table.set_index("method", verify_integrity=True)
    controls = ch.MAIN if scope == "all" else SEARCH_BASELINES
    rows = []
    for name in (
        (FIRST,)
        if scope == "all"
        else (
            FIRST,
            br.MIX,
            "paired_expanded",
            br.PROPOSE,
            "retained_22",
            "retained_251",
        )
    ):
        ref = [
            x
            for x in controls
            if x != name
            and (
                name in (br.PROPOSE, "retained_22", "retained_251")
                or x not in br.SEARCH
            )
        ]
        high = t.loc[ref, "hits"].max()
        best = sorted(k for k in ref if t.loc[k, "hits"] == high)
        count = t.loc[name, "hits"]
        p = t.loc[name, "tail"]
        rows.append(
            {
                "method": name,
                "hits": count,
                "best": "|".join(best),
                "best_hits": high,
                "margin": count - high,
                "tail": p,
                "lab": count - high >= 2 and p <= 0.05,
                "transfer": bool(transfer),
            }
        )
    result = pd.DataFrame(rows)
    result["lab_pass"] = result.lab
    if scope != "all":
        both = result.loc[
            result.method.isin(["retained_22", "retained_251"]), "lab"
        ].all()
        result.loc[result.method == br.PROPOSE, "lab_pass"] &= both
    result["advance"] = result.lab_pass & result.transfer
    return result


def counts(orders, panels, transfer):
    main = panels[bl.MAIN]
    if set(orders.scope) != set(SCOPES) or set(orders.train) != set(bd.TRAIN):
        raise ValueError("Missing comparisons")
    results = []
    by_panel = []
    comparisons = []
    ledger = []
    tests = []
    for (scope, n), g in orders.groupby(["scope", "train"]):
        mask = main.eligible if scope == "all" else main[scope]
        u = main[mask]
        if not u.enough.all() or len(u) < ch.N:
            raise ValueError("Unresolved primary")
        methods = ch.MAIN if scope == "all" else br.GROUPS
        picks = check_scope(g, methods, u.index)
        pos = int(u.passes.sum())
        rows = []
        for k, ids in picks.items():
            t = u.loc[ids]
            q = g[g.method == k].set_index("inchikey").loc[u.index]
            freq = int(t.passes.sum())
            row = {
                "scope": scope,
                "train": n,
                "method": k,
                "available": len(u),
                "positive_pool": pos,
                "expected": ch.N * pos / len(u),
                "hits": freq,
                "tail": hypergeom.sf(freq - 1, len(u), pos, ch.N),
                "continuous": spearmanr(q.score, u["mean"]).statistic
                if k != "alphabetical"
                else np.nan,
                "overlap": len(set(ids) & set(picks[FIRST])),
                "above": t.repeats.sum(),
                "plate": t.plate_repeats.sum(),
                "on_roster": t.roster.sum(),
                "original_peak": t.in_range.sum(),
                "original_hit": t.level_and_response.sum(),
                "known": t.blood_estimate.ne("unknown").sum(),
                "low": t.passes_low.sum(),
                "high": t.passes_high.sum(),
                "hit_low": t.hit_low.sum(),
                "hit_high": t.hit_high.sum(),
            }
            rows.append(row)
            for panel, s in panels.items():
                a = s.loc[ids]
                by_panel.append(
                    {
                        "scope": scope,
                        "train": n,
                        "method": k,
                        "panel": panel,
                        "n": len(a),
                        "resolved": a.enough.sum(),
                        "missing": (~a.enough).sum(),
                        "hits": a.passes.sum(),
                        "hit_low": a.hit_low.sum(),
                        "hit_high": a.hit_high.sum(),
                    }
                )
            ledger.append(
                t.assign(
                    scope=scope, train=n, method=k, rank=np.arange(ch.N) + 1
                ).reset_index()
            )
        frame = pd.DataFrame(rows)
        results.append(frame)
        decisions = gate(scope, frame, transfer.at[n, "overall"])
        tests.append(decisions.assign(scope=scope, train=n))
        scores = frame.set_index("method").hits
        names = {FIRST}
        if scope != "all":
            names.update([br.MIX, br.PROPOSE, "starter"])
        # Comparison is always method minus reference. Do not redraw lists.
        cache = {}
        for k, ids in picks.items():
            for ref in sorted(names):
                other = picks[ref]
                key = tuple(sorted(ids)), tuple(sorted(other))
                if key not in cache:
                    cache[key] = paired(ids, other, u)
                comparisons.append(
                    dict(
                        scope=scope,
                        train=n,
                        method=k,
                        reference=ref,
                        shared=len(set(ids) & set(other)),
                        changed=ids != other,
                        extra=scores[k] - scores[ref],
                        **cache[key],
                    )
                )
    if len(tests) != len(SCOPES) * len(bd.TRAIN):
        raise ValueError("Missing training set")
    return (
        pd.concat(results, ignore_index=True),
        pd.DataFrame(by_panel),
        pd.DataFrame(comparisons),
        pd.concat(ledger, ignore_index=True),
        pd.concat(tests, ignore_index=True),
    )


def recognition(data, folder, axes, compounds, values):
    """Identify drugs within the same donors using the same genes across methods."""
    result = []
    a = next(
        (t, x) for panel, t, x, _ in bl.profiles(folder, axes.index) if panel == bl.MAIN
    )
    observations, x = a
    mapping = compounds.reset_index().set_index("inchikey", verify_integrity=True)
    for (scope, space), (ids, genes, lines) in data.items():
        if scope not in SCOPES:
            continue
        ix = axes.index.get_indexer(genes)
        if ix.min() < 0 or not genes.is_unique or len(ix) < 100:
            raise ValueError("Missing common genes")
        ordered = mapping.loc[ids]
        forecasts = {k: (v[ordered["index"]] - v[-1])[:, ix] for k, v in values.items()}
        forecasts["LINCS"] = lines
        obs = {}
        for who, s in observations[observations.kind == "test"].groupby("unit"):
            index = (
                s.reset_index()
                .set_index("drug", verify_integrity=True)
                .loc[ordered.drug, "index"]
            )
            obs[who] = x[index.to_numpy()][:, ix]
        if len(obs) != 3:
            raise ValueError("Lost a donor")
        axis = axes.loc[genes, ch.REF].to_numpy()
        for who, actual in obs.items():
            others = np.mean([m for key, m in obs.items() if key != who], axis=0)
            for tag, forecast in {**forecasts, be.READ: others}.items():
                pct, match, top = be.recognition(actual, forecast)
                result.append(
                    pd.DataFrame(
                        {
                            "scope": scope,
                            "space": space,
                            "genes": len(ix),
                            "unit": who,
                            "starter": tag,
                            "inchikey": ids,
                            "identification": pct,
                            "highest": top,
                            "cosine": match,
                            "opposition": ch.opposition(actual, axis),
                            "predicted": ch.opposition(forecast, axis),
                        }
                    )
                )
    table = pd.concat(result, ignore_index=True)
    out = []
    for (scope, space, genes), g in table.groupby(["scope", "space", "genes"]):
        s = be.summarize(g.assign(panel=bl.MAIN))
        out.append(s.assign(scope=scope, space=space, genes=genes))
    return table, pd.concat(out, ignore_index=True)


def run(folder, check=False):
    axes, compounds, values, original, _ = ch.frozen()
    orders = frozen_sets(original)
    bl.run(folder, True)
    panels = universe()
    transfer = cd.read(bd.B / "transfer.csv").set_index("train", verify_integrity=True)
    summary, sensitivity, diffs, ledger, results = counts(orders, panels, transfer)
    plain = (
        summary.loc[summary.scope == "all"].set_index(["train", "method"]).sort_index()
    )
    prev = cd.read(bd.B / "yields.csv")
    base = prev[prev.primary_set].set_index(["train", "method"]).sort_index()
    if not plain.index.equals(base.index):
        raise ValueError("Original lists changed")
    for col in ["available", "positive_pool", "hits", "tail", "expected", "continuous"]:
        np.testing.assert_allclose(
            plain[col].astype(float),
            pd.to_numeric(base[col], errors="coerce"),
            rtol=1e-12,
            atol=1e-12,
            equal_nan=True,
        )
    ident, stats = recognition(
        br.views(bs.panels(folder, True)), folder, axes, compounds, values
    )
    for name, t in [
        ("totals.csv", summary),
        ("sensitivity.csv", sensitivity),
        ("paired.csv.gz", diffs),
        ("ledger.csv.gz", ledger),
        ("decision.csv", results),
        ("identity.csv.gz", ident),
        ("recognition.csv", stats),
    ]:
        bs.save(name, t, check)
    print(
        results[results.scope.isin(["all", "near", "exact"])][
            ["train", "scope", "method", "hits", "best_hits", "lab_pass", "advance"]
        ].to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check)
