"""Score historical compounds. Separately check whether shuffling test inputs matters."""

import argparse

import numpy as np
import pandas as pd
from scipy.linalg import solve
from scipy.stats import rankdata

from freeze import verify
from history import historic, values, verify_history
from judge import diff, precision
from study import (
    BASE,
    CONFIG,
    EXTRA,
    HERE,
    MAIN,
    OLD,
    SEEDS,
    STUDY,
    K,
    modelname,
    models,
    read,
    save,
)


def scramble(t, s, outcomes):
    # Reconstruct the locked linear rule, holding the learned coefficients fixed.
    y = t.outcome.to_numpy()
    z = np.tanh(10 * (t[models].to_numpy() - t.center.to_numpy()[:, None]))
    train = t.fold.ge(0).to_numpy()
    mu = z[train].mean(0)
    yavg = y[train].mean()
    design = z[train] - mu
    coeff = solve(
        design.T @ design + np.eye(len(mu)),
        design.T @ (y[train] - yavg),
        assume_a="pos",
    )
    u = z[~train] - mu
    fixed = yavg + u[:, :13] @ coeff[:13]
    moving = u[:, 13:] @ coeff[13:]
    np.testing.assert_array_equal(t.key[~train], s.key)
    np.testing.assert_allclose(s[EXTRA], fixed + moving, rtol=1e-12, atol=1e-12)
    has = t.available.to_numpy()[~train]
    if not np.all(z[~train][~has, 13:] == 0):
        raise ValueError("Unmeasured profile changed")
    eligible = np.flatnonzero(has)
    observed = outcomes.loc[s.key, "target_call"].eq("pass").to_numpy(int)
    rng = np.random.default_rng(221217)
    match = []
    for i in range(1001):
        if not i:
            score = s[EXTRA].to_numpy()
        else:
            score = (fixed + moving).copy()
            score[eligible] = fixed[eligible] + moving[rng.permutation(eligible)]
        order = np.argsort(-score, kind="stable")[:K]
        match.append(int(observed[order].sum()))
    return match


def run(check):
    s, orders = verify_history()
    t = historic()
    if not t.key.equals(s.key):
        raise ValueError("Different test panel")
    allrows = read(OLD / "assays.csv").set_index("key")
    b = allrows.loc[s.key].copy()
    b["family"] = t.family.to_numpy()
    if (
        not b.role.eq("history").all()
        or not b.target_call.isin(["pass", "fail"]).all()
        or not b.target.gt(CONFIG["cutoff"]).equals(b.target_call.eq("pass"))
    ):
        raise ValueError("Historical outcome changes")
    b = b[
        [
            "name",
            "family",
            "inchikey",
            "target",
            "target_n",
            "target_call",
            "lower",
            "lower_n",
            "lower_call",
            "threshold",
            "growth_10",
            "panel_10",
            "a549_10",
            "unbound",
            "total",
            "two_doses",
        ]
    ]
    b["usable"] = s.set_index("key")["THP-1 direct"].notna()
    b["hit"] = b.target_call.eq("pass").astype(int)
    details = []
    comparisons = []
    for pool, selection in orders.items():
        w = b if pool == "all" else b[b.usable]
        known = w.hit.to_dict()
        for method, keys in selection.items():
            x = w.loc[keys]
            scores = s.set_index("key").loc[w.index, method].to_numpy()
            if not np.isfinite(scores).all():
                raise ValueError("Nonfinite test result")
            details.append(
                {
                    "pool": pool,
                    "method": method,
                    "n": len(w),
                    "families": w.family.nunique(),
                    "signals": w.hit.sum(),
                    "hits": x.hit.sum(),
                    "misses": w.hit.sum() - x.hit.sum(),
                    "hit_families": x[x.hit.eq(1)].family.nunique(),
                    "two_levels": x.two_doses.eq("pass").sum(),
                    "lower_unknown": x.lower_call.eq("unknown").sum(),
                    "growth_unknown": x.growth_10.eq("unknown").sum(),
                    "growth_warning": x.growth_10.eq("warning").sum(),
                    "average_precision": precision(w.hit.to_numpy(), scores),
                    "spearman": np.corrcoef(rankdata(w.target), rankdata(scores))[0, 1],
                    "names": "|".join(x.loc[x.hit.eq(1), "name"]),
                }
            )
        trial = [(EXTRA, BASE)] + [
            (modelname(MAIN, "with", seed), modelname(MAIN, "without", seed))
            for seed in SEEDS
        ]
        for a, old in trial:
            comparisons.append(
                dict(
                    pool=pool,
                    first=a,
                    second=old,
                    **diff(
                        selection[a], selection[old], known, w.family.to_dict(), True
                    ),
                )
            )
    for name in (BASE, EXTRA):
        b["rank_" + name] = (
            s.set_index("key")[name].rank(method="first", ascending=False).astype(int)
        )
    draws = pd.DataFrame(
        {
            "draw": np.arange(1001),
            "listed": scramble(read(HERE / "features_100.csv.gz"), verify(), allrows),
            "history": scramble(values(), s, b),
        }
    )
    for frame, name in [
        (b.reset_index(), "history_drugs"),
        (pd.DataFrame(details), "history_methods"),
        (pd.DataFrame(comparisons), "history_differences"),
        (draws, "scramble"),
    ]:
        save(frame, name + ".csv", check)
    print(
        STUDY,
        draws.iloc[0].to_list(),
        [
            int((draws[k].iloc[1:] >= draws[k].iloc[0]).sum())
            for k in ["listed", "history"]
        ],
    )
    print(comparisons[0])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
