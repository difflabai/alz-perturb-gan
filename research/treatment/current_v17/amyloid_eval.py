"""Adjudicate the frozen equal-budget lists and audit every paired comparison."""

import argparse
from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

import amyloid_fit as af
from amyloid_fit import ALPHA, MAIN, ROOT, ROUND, a, m, s

DRAWS = 10000
SEED = 20122026
N = 20
FIVE = "Five neighbors"
BASE = [FIVE, "Tau and ATP margin", "Earlier network"]
METHOD = ["Original best", "Example mean", "Random search", "Local search", "Ridge"]
ARMS = list(af.CUT)[1:]


def normalize(k):
    return str(int(k)) if k.isdecimal() else k


def retests(t):
    """Preserve the original one-to-one retest joins, even after identity corrections."""
    rows = pd.read_csv(
        a.ARCH / "sample_results.csv",
        dtype={"library_id": str},
        keep_default_na=False,
        na_values={
            f"retest_{k}": [""] for k in ["source_row", "ab40", "ab42", "ratio"]
        },
        float_precision="round_trip",
    )
    ret = pd.read_csv(
        a.ARCH / "retest.csv",
        dtype={"library_id": str},
        keep_default_na=False,
        na_values={k: [""] for k in ["ab40", "ab42", "ratio"]},
        float_precision="round_trip",
    )
    ids = s.table(ROOT / "mapping.csv").fillna("")
    if (
        not np.array_equal(rows.source_row, ids.source_row)
        or not np.array_equal(rows.screen_name, ids.screen_name)
        or not np.array_equal(rows.parent, ids.original)
    ):
        raise ValueError("Retest roster drift")
    match = rows.retest_source_row.notna()
    if rows.loc[match, "retest_source_row"].duplicated().any():
        raise ValueError("Reused retest")
    v = rows.loc[match].reset_index(drop=True)
    u = (
        ret.set_index("source_row", verify_integrity=True)
        .loc[v.retest_source_row]
        .reset_index(drop=True)
    )
    if (
        not u.library_id.map(normalize).equals(v.library_id.map(normalize))
        or v.library_id.eq("").any()
    ):
        raise ValueError("Changed library ID")
    for field in ["ab40", "ab42", "ratio"]:
        np.testing.assert_allclose(
            v["retest_" + field], u[field], rtol=0, atol=1.0e-13, equal_nan=True
        )
    # Primary and retest names can be synonyms only when the original parent link was valid.
    changed = ids.loc[match, "reason"].ne("unchanged").to_numpy()
    linked = (u.screen_name.eq(v.screen_name) | (~changed & v.parent.ne(""))).to_numpy()
    accepted = rows.source_row.isin(v.source_row[linked]) & ids.paired
    measured = accepted & rows.retest_ab42.notna() & rows.retest_ratio.notna()
    passed = measured & rows.retest_ab42.le(0.90) & rows.retest_ratio.le(1.0)
    q = ids.loc[ids.paired, ["key", "source_row", "screen_name"]].copy()
    q["accepted"] = accepted
    q["measured"] = measured
    q["retest_hit"] = passed
    q["retest_miss"] = measured & ~passed
    for col in ["retest_source_row", "retest_ab42", "retest_ratio"]:
        q[col] = rows[col].where(accepted)
    y = (
        q.groupby("key")
        .agg(
            rows=("source_row", "size"),
            readings=("measured", "sum"),
            retest_miss=("retest_miss", "any"),
            retest_hit=("retest_hit", "all"),
            retest_ab42=("retest_ab42", "max"),
            retest_ratio=("retest_ratio", "max"),
        )
        .loc[t.key]
    )
    if not np.array_equal(y.rows, t.rows):
        raise ValueError("Parent coverage")
    return q, y.drop(columns="rows")


def outcomes(t):
    q, lower = retests(t)
    z = (
        t[["key", "name", "listed", "family", "fold", "strict", "rows", "primary"]]
        .merge(a.data(t.key), on="key", validate="one_to_one")
        .join(lower, on="key", validate="one_to_one")
    )
    if not np.array_equal(z.key, t.key) or z.joint.isna().any():
        raise ValueError("Outcomes")
    z["peptide"] = z.ab42.le(0.8) & z.ratio.le(1.0)
    z["loss"] = z.survival.lt(0.9)
    z["failed_cell_check"] = z.peptide & z.loss
    z["repeated"] = z.joint & z.retest_hit
    z["unknown"] = z.joint & ~(z.retest_miss | z.retest_hit)
    z["complete"] = z.readings.eq(z.rows)
    if not z.joint.equals(z.peptide & ~z.loss) or (z.retest_hit & ~z.complete).any():
        raise ValueError("Outcome logic")
    return q, z


def indicators(t, choices):
    result = []
    for rule in af.rules():
        c = choices[choices.rule.eq(rule)]
        if not c.key.is_unique or len(c) != N or not c.fold.value_counts().eq(5).all():
            raise ValueError("Invalid list")
        result.append(t.key.isin(c.key).to_numpy())
    return np.column_stack(result)


def weights(family, draws=DRAWS):
    levels = np.unique(family)
    return np.random.default_rng(SEED).multinomial(
        len(levels), np.full(len(levels), 1 / len(levels)), size=draws
    )


def bootstrap(family, w, picks, events):
    _, index = np.unique(family, return_inverse=True)
    if w.shape[1] != index.max() + 1:
        raise ValueError("Unpaired resampling")
    totals = np.zeros((w.shape[1], picks.shape[1]), float)
    np.add.at(totals, index, picks * events[:, None])
    # Fixed lists. A family receives its draw multiplicity in every rule.
    return w.astype(float) @ totals


def paired(picks, z, draws):
    b = af.rules()
    largest = z.family.value_counts().idxmax()
    keep = z.family.ne(largest).to_numpy()[:, None]
    event = picks * z.joint.to_numpy()[:, None]
    draws_hit = bootstrap(z.family.to_numpy(), draws, picks, z.joint.to_numpy())
    dif = draws_hit[:, [b.index(MAIN)]] - draws_hit
    limits = np.quantile(dif, [0.025, 0.975], axis=0)
    lo, hi = np.quantile(draws_hit, [0.025, 0.975], axis=0)
    hit = event.sum(axis=0)
    few = (event & keep).sum(axis=0)
    report = []
    for j, r in enumerate(b):
        h0 = int(hit[b.index(MAIN)] - hit[j])
        h1 = int(few[b.index(MAIN)] - few[j])
        seed_dif = {}
        for seed in m.SEPARATE:
            target = af.label(r, seed) if r in ARMS else r
            seed_dif[seed] = int(hit[b.index(seed)] - hit[b.index(target)])
        report.append(
            {
                "rule": r,
                "hits_low": lo[j],
                "hits_high": hi[j],
                "extra": h0,
                "extra_low": limits[0, j],
                "extra_high": limits[1, j],
                "slots_after_removal": int((picks[:, j] & keep[:, 0]).sum()),
                "hits_after_removal": int(few[j]),
                "extra_after_removal": h1,
                "vs_seed22": seed_dif[m.SEPARATE[0]],
                "vs_seed251": seed_dif[m.SEPARATE[1]],
                "advantage": bool(
                    h0 >= 2
                    and h1 > 0
                    and limits[0, j] > 0
                    and min(seed_dif.values()) > 0
                ),
            }
        )
    return pd.DataFrame(report)


def ranking(frac, t, all_scores, z):
    p = all_scores[all_scores.fraction.eq(frac)].sort_values("key")
    if not np.array_equal(p.key, t.key) or not np.array_equal(t.key, z.key):
        raise ValueError("Score alignment")
    scores = p[af.rules()].to_numpy(float)
    group = p.fold.to_numpy()
    family = t.family.to_numpy()
    y = z.joint.to_numpy()
    i, j = m.pairs(group, family, y)
    if not len(i):
        raise ValueError("No valid pair")
    cr = (scores[i] > scores[j]) + 0.5 * (scores[i] == scores[j])
    info = []
    for g in range(s.SPLITS):
        inside = group == g
        npair = (group[i] == g).sum()
        for k, name in enumerate(af.rules()):
            ap = (
                average_precision_score(y[inside], scores[inside, k])
                if len(np.unique(y[inside])) == 2
                else np.nan
            )
            info.append(
                {
                    "rule": name,
                    "fraction": frac,
                    "fold": g,
                    "n": inside.sum(),
                    "joint": y[inside].sum(),
                    "pairs": npair,
                    "credit": cr[group[i] == g, k].mean() if npair else np.nan,
                    "average_precision": ap,
                }
            )
    table = pd.DataFrame(info)
    return table, pd.DataFrame(
        {
            "rule": af.rules(),
            "pairs": len(i),
            "credit": cr.mean(0),
            "average_precision": table.groupby("rule")
            .average_precision.mean()
            .loc[af.rules()]
            .values,
        }
    )


def summarize(frac, t, all_scores, z, q, draws):
    p = indicators(t, q)
    folds, ranking_data = ranking(frac, t, all_scores, z)
    grouped = z.groupby("fold").joint.mean()
    chance = m.N * grouped.sum()
    overlap = []
    for j, k in combinations(range(len(af.rules())), 2):
        both = p[:, j] & p[:, k]
        overlap.append(
            {
                "fraction": frac,
                "first": af.rules()[j],
                "second": af.rules()[k],
                "common": both.sum(),
                "joint": z.joint[both].sum(),
            }
        )
    base = p[:, af.rules().index(MAIN)]
    rows = []
    for j, r in enumerate(af.rules()):
        sel = z[p[:, j]]
        hits = sel[sel.joint]
        rows.append(
            {
                "rule": r,
                "fraction": frac,
                "slots": len(sel),
                "chance": chance,
                "peptide": sel.peptide.sum(),
                "hits": len(hits),
                "hit_groups": hits.fold.nunique(),
                "hit_families": hits.family.nunique(),
                "low_survival": sel.loss.sum(),
                "failed_cell_check": sel.failed_cell_check.sum(),
                "repeated": sel.repeated.sum(),
                "possible": sel.repeated.sum() + sel.unknown.sum(),
                "known_retests": sel.complete.sum(),
                "known_retests_of_hits": hits.complete.sum(),
                "unresolved_of_hits": hits.unknown.sum(),
                "retest_missed": hits.retest_miss.sum(),
                "strict_slots": sel.strict.sum(),
                "strict_hits": hits.strict.sum(),
                "strict_repeated": (hits.strict & hits.repeated).sum(),
                "original_slots": sel.key.isin(t.key[t.unchanged]).sum(),
                "original_hits": hits.key.isin(t.key[t.unchanged]).sum(),
                "shared": (base & p[:, j]).sum(),
                "shared_hits": (base & p[:, j] & z.joint.to_numpy()).sum(),
            }
        )
    detail = paired(p, z, draws).merge(ranking_data, on="rule", validate="one_to_one")
    return (
        pd.DataFrame(rows).merge(detail, on="rule", validate="one_to_one"),
        folds,
        pd.DataFrame(overlap),
    )


def decision(summary):
    full = summary[summary.fraction == 1.0].set_index("rule", verify_integrity=True)
    main = full.loc[MAIN]
    threshold = bool(
        main.hits >= 3
        and main.hits >= 2 * main.chance
        and main.hit_families >= 3
        and main.hit_groups >= 3
        and main.repeated >= 2
        and main.low_survival <= full.loc[FIVE, "low_survival"]
    )
    primary = bool(threshold and full.loc[BASE, "advantage"].all())
    return {
        "primary": primary,
        "minimum": threshold,
        "search": bool(primary and full.loc[METHOD, "advantage"].all()),
        "passes": {r: bool(full.loc[r, "advantage"]) for r in BASE + METHOD + ARMS},
        "inputs": s.stamp(ROOT / "lock.json"),
        "draws": DRAWS,
        "seed": SEED,
    }


def run(check):
    t, z, q = af.frozen()
    detail, v = outcomes(t)
    groups = weights(t.family.to_numpy())
    rows = [summarize(frac, t, z, v, q[q.fraction.eq(frac)], groups) for frac in ALPHA]
    summary, folds, overlap = [
        pd.concat(vs, ignore_index=True) for vs in zip(*rows, strict=True)
    ]
    hitlist = q.merge(v, on=["key", "fold"], validate="many_to_one")
    report = decision(summary)
    if len(hitlist) != len(q):
        raise ValueError("Missing choice")
    adjudication = pd.DataFrame(
        {"id": af.names(t).to_numpy(), "outcome": np.where(v.joint, "pass", "fail")}
    )
    totals = (
        v.groupby("fold")
        .agg(
            parents=("key", "size"),
            peptide=("peptide", "sum"),
            joint=("joint", "sum"),
            families=("family", "nunique"),
            loss=("loss", "sum"),
            failed_cell_check=("failed_cell_check", "sum"),
            repeated=("repeated", "sum"),
            unresolved=("unknown", "sum"),
            complete=("complete", "sum"),
        )
        .reset_index()
    )
    for path, frame in [
        (ROOT / "retests.csv", detail),
        (ROOT / "outcomes.csv", v),
        (ROOT / "totals.csv", totals),
        (ROOT / "all_picks.csv.gz", hitlist),
        (ROOT / "summary.csv", summary),
        (ROOT / "folds.csv", folds),
        (ROOT / "overlap.csv.gz", overlap),
        (ROUND / "outcomes.csv", adjudication),
        (ROOT / "decision.json", report),
    ]:
        s.save(path, frame, check)
    print(totals.sum().drop("fold").to_dict(), report["primary"], report["search"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
