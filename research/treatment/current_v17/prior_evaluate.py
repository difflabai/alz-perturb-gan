"""Join the signed orders to the screen calls and compare equal-length shortlists."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import hypergeom

from iteration_scope import local_imports, require_local

with local_imports():
    import family_metrics as fm
    import prior_rank as locked
    import recheck_eval as screen
    from prior_rank import PG, ROUND, D, N, P, bank, it, save
require_local(locked, bank, it, fm, screen, screen.fit)
YES, NO, OPEN = bank.data.YES, bank.data.NO, bank.data.OPEN
BOOT = 10000
SEED = 20261221


def outcomes(u):
    # Check the full CID, SID and structure before joining any grades.
    t = bank.roster.source()
    m = screen.materials(t)
    used = m[m.include].set_index("key", verify_integrity=True).loc[u.key].reset_index()
    if not np.array_equal(
        used[["key", "sid", "family"]], u[["key", "sid", "family"]]
    ) or not np.array_equal(used.cid.astype(str), u.cid.astype(str)):
        raise ValueError("Wrong material")
    ids = used.sid
    subsequent = bank.read(bank.K / "later.csv.gz")
    later = subsequent[subsequent.sid.isin(ids)]
    calls = later.pivot(index="sid", columns="aid", values="call").loc[
        ids, bank.data.LATER
    ]
    if (
        not calls.isin([YES, NO, OPEN]).all().all()
        or list(map(bank.data.ids.calls.require, calls.values.tolist()))
        != used.result.tolist()
    ):
        raise ValueError("Wrong later grades")
    extra = [k for k in used if k not in u]
    joined = pd.concat([u, used[extra]], axis=1)
    joined["id"] = "SID " + joined.sid.astype(str) + " (" + joined.key + ")"
    return joined, later


def resample(frame, orders, k):
    if len(frame) <= k:
        return None, 0
    counts, ix = fm.resamples(frame, "family", False, BOOT, SEED)
    hits, ok = fm.weighted_hits(
        counts, ix, frame.result.eq(YES).to_numpy(), [(0, orders)], k
    )
    if (
        not ok.all()
        or hits.shape != (BOOT, orders.shape[1])
        or hits.min() < 0
        or hits.max() > k
    ):
        raise ValueError("Insufficient families for resampling")
    return hits, BOOT


def metrics(frame, ordered, k, main=PG):
    if (
        not frame.key.is_unique
        or not frame.family.ne("").all()
        or not frame.result.isin([YES, NO, OPEN]).all()
        or not len(frame) >= k >= 1
    ):
        raise ValueError("No distinct compounds or unknown grade")
    names = list(ordered)
    o = np.column_stack(
        [pd.Index(frame.key).get_indexer(ordered[name]) for name in names]
    )
    if (
        not np.array_equal(frame.index, np.arange(len(frame)))
        or any(
            len(keys) != len(frame) or set(keys) != set(frame.key)
            for keys in ordered.values()
        )
        or main not in names
    ):
        raise ValueError("Different candidates")
    simulated, n = resample(frame, o, k)
    hits = frame.result.eq(YES).to_numpy()
    missing = frame.result.eq(OPEN).to_numpy()
    good = frame.revised.eq(YES).to_numpy()
    first = frame["first"].eq(YES).to_numpy()
    a = names.index(main)
    h = hits[o[:k]].sum(axis=0)
    families = [frame.family.iloc[ix[hits[ix]]].nunique() for ix in o[:k].T]
    if n:
        pairs = simulated[:, [a]] - simulated
        q = np.quantile(pairs, [0.025, 0.975], axis=0)
    else:
        q = np.full((2, len(names)), np.nan)
    rows = []
    for i, name in enumerate(names):
        ids = o[:k, i]
        plus = np.setdiff1d(o[:k, a], ids)
        minus = np.setdiff1d(ids, o[:k, a])
        gain = h[a] - h[i]
        low = gain - missing[minus].sum()
        high = gain + missing[plus].sum()
        meets = bool(
            n
            and i != a
            and gain >= 2
            and families[a] >= families[i]
            and q[0, i] > 0
            and low > 0
        )
        rows.append(
            {
                "method": name,
                "pool": len(frame),
                "budget": k,
                "confirmed": h[i],
                "unresolved": missing[ids].sum(),
                "failed": k - h[i] - missing[ids].sum(),
                "families": families[i],
                "first_and_later": (first[ids] & hits[ids]).sum(),
                "revised_and_later": (good[ids] & hits[ids]).sum(),
                "overlap": k - len(plus),
                "gain": gain,
                "main_only_unknown": missing[plus].sum(),
                "other_only_unknown": missing[minus].sum(),
                "gain_min": low,
                "gain_max": high,
                "bootstrap": n,
                "lower": q[0, i],
                "upper": q[1, i],
                "passes": meets,
            }
        )
    return pd.DataFrame(rows)


def order(t):
    return {
        name: d.sort_values("position").key.tolist()
        for name, d in t.groupby("method", sort=False)
    }


def evaluate(frame, ranks):
    pairs = []
    curves = []
    summary = []
    for roster in locked.LISTS:
        f = (
            frame
            if roster == "reserved"
            else frame[frame["product"]].reset_index(drop=True)
        )
        p = locked.compared(ranks, roster)
        k = min(len(f), N)
        v = metrics(f, order(p), k)
        pairs.append(v.assign(roster=roster))
        alt = v[~v.method.eq(PG)]
        hits = int(f.result.eq(YES).sum())
        pg = int(v.loc[v.method.eq(PG), "confirmed"].item())
        summary.append(
            {
                "roster": roster,
                "candidates": len(f),
                "families": f.family.nunique(),
                "budget": k,
                "confirmed": hits,
                "unknown": f.result.eq(OPEN).sum(),
                "failed": f.result.eq(NO).sum(),
                "passing_families": f.loc[f.result.eq(YES), "family"].nunique(),
                "new_confirmed": (f.result.eq(YES) & ~f.earlier).sum(),
                "primary_and_later": f.joint.eq(YES).sum(),
                "revised_and_later": f.updated_joint.eq(YES).sum(),
                "best_comparator": alt.confirmed.max(),
                "max_possible_gain": min(k, hits) - alt.confirmed.max(),
                "model": pg,
                "expected": k * hits / len(f),
                "random_at_least": hypergeom.sf(pg - 1, len(f), hits, k),
                "all_pass": bool(k < len(f) and alt.passes.all()),
            }
        )
        s = ranks[ranks.roster.eq(roster)]
        top = set(order(p)[PG][:k])
        for job, q in s.groupby("job"):
            for name, sub in q.groupby("method"):
                use = sub[sub.picked]
                y = f.set_index("key").loc[use.key]
                if (
                    len(y) != k
                    or len(set(y.index)) != k
                    or not np.array_equal(y.id, use.id)
                ):
                    raise ValueError("Unequal budget or identity mismatch")
                curves.append(
                    {
                        "roster": roster,
                        "job": job,
                        "method": name,
                        "confirmed": y.result.eq(YES).sum(),
                        "unresolved": y.result.eq(OPEN).sum(),
                        "failed": y.result.eq(NO).sum(),
                        "passing_families": y.loc[y.result.eq(YES), "family"].nunique(),
                        "overlap_main": len(set(y.index) & top),
                    }
                )
    return (
        pd.concat(pairs, ignore_index=True),
        pd.DataFrame(curves),
        pd.DataFrame(summary),
    )


def run(check):
    u, ranks = locked.frozen()
    frame, later = outcomes(u)
    pairs, curves, summary = evaluate(frame, ranks)
    judged = frame[["id", "result"]].rename(columns={"result": "outcome"})
    display = frame[
        [
            "key",
            "display",
            "product",
            "earlier",
            "history",
            "withdrawal_flag",
            "primary",
            "revised",
            "result",
            "disagreement",
            "updated_joint",
        ]
    ].copy()
    score = ranks[(ranks.job == "all") & (ranks.roster == "reserved")].pivot(
        index="key", columns="method", values="position"
    )
    display = display.join(
        score[[PG, it.BASE, locked.LAB, locked.PAST]], on="key"
    ).sort_values(PG)
    for name, rows in [
        ("audit.csv", frame),
        ("later.csv", later),
        ("results.csv", display),
        ("pairs.csv", pairs),
        ("curves.csv", curves),
        ("summary.csv", summary),
    ]:
        save(P / name, rows, check)
    save(ROUND / "outcomes.csv", judged, check)
    print(D, summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(**vars(parser.parse_args()))
