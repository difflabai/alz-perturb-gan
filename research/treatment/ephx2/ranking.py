"""Run the frozen sEH ordering rules on the same eight structures."""

import argparse
import itertools

import numpy as np
import pandas as pd

from catalog import HERE, publish

ORDER = ["reference", "weak"]


def panel():
    d = pd.read_csv(HERE / "panel.csv")
    assert (
        d.name.is_unique
        and len(d) == 8
        and d.groupby("pair").role.nunique().eq(2).all()
    )
    return d.set_index("name")[["pair", "role", "chemistry"]]


def auc(x, pos):
    x = np.array(x)
    delta = x[pos, None] - x[~pos]
    return ((delta > 0) + 0.5 * (delta == 0)).mean()


def evaluate(scores, meta):
    # Scores have one column per profile. The molecule is the ranking unit.
    assert scores.index.is_unique and set(scores.index) == set(meta.index)
    values = scores.loc[meta.index].values
    assert np.isfinite(values).all()
    pos = meta.role.eq("reference").values
    mean = values.mean(1)
    arms = np.array([g.index.values for _, g in meta.reset_index().groupby("pair")])
    assert arms.shape == (4, 2) and np.all(pos[arms].sum(1) == 1)
    ref_ix = np.array([pair[pos[pair]][0] for pair in arms])
    weak_ix = np.array([pair[~pos[pair]][0] for pair in arms])
    gap = values[ref_ix] - values[weak_ix]
    ordering = auc(mean, pos)
    all_labels = np.array(
        [np.isin(np.arange(8), idx) for idx in itertools.combinations(range(8), 4)]
    )
    swaps = np.array([np.isin(np.arange(8), idx) for idx in itertools.product(*arms)])
    assert len(all_labels) == 70 and len(swaps) == 16
    res = {
        "scores": values.shape[1],
        "reference_mean": mean[pos].mean(),
        "weak_mean": mean[~pos].mean(),
        "wins": int((gap.mean(1) > 0).sum()),
        "ties": int((gap.mean(1) == 0).sum()),
        "win_every_profile": int((gap > 0).all(1).sum()),
        "min_reference_average_by_profile": values[pos].mean(0).min(),
        "min_reference": values[pos].min(),
        "auc": ordering,
        "min_profile_auc": min(auc(c, pos) for c in values.T),
        "uniform_tail": np.mean([auc(mean, q) >= ordering for q in all_labels]),
        "swap_tail": np.mean([auc(mean, q) >= ordering for q in swaps]),
    }
    scores_avg = pd.Series(mean, index=meta.index)
    results = (
        meta[["pair", "role"]]
        .assign(
            score=scores_avg,
            rank=scores_avg.rank(method="average", ascending=False),
            min_by_profile=values.min(1),
            max_by_profile=values.max(1),
        )
        .reset_index()
    )
    omissions = []
    for i, name in enumerate(meta.index):
        keep = np.arange(8) != i
        omissions.append(
            {
                "omitted": name,
                "auc": auc(mean[keep], pos[keep]),
                "mean_gap": mean[pos & keep].mean() - mean[~pos & keep].mean(),
                "reduced_min_profile_auc": min(
                    auc(c[keep], pos[keep]) for c in values.T
                ),
            }
        )
    return res, results.sort_values(["rank", "name"]), pd.DataFrame(omissions)


def combined(projections, extra=None):
    meta = panel()
    tau = pd.read_csv(HERE / "tau.csv").set_index("name")
    assert set(meta.index) == set(tau.index) and not tau.training_match.any()
    sets = {
        ("all", "chemistry"): meta[["chemistry"]],
        ("all", "tau"): tau[["tau_margin"]],
    }
    means = projections[projections.seed.eq("average")]
    assert means.shape[0] == 72
    for kind, group in means.groupby("project"):
        assert (
            group.profile.nunique() == {"neuron": 3, "basal": 4, "osteoclast": 2}[kind]
        )
        for name in ("direct", "empirical", "v17"):
            sets[kind, name] = group.pivot(index="name", columns="profile", values=name)
    if extra is not None:
        sets["neuron", "allele"] = extra
    else:
        assert len(sets) == 11
    summary = []
    ranks = []
    omissions = []
    for (kind, rule), s in sets.items():
        row, sc, om = evaluate(s, meta)
        ids = {"project": kind, "rule": rule}
        summary.append({**ids, **row})
        ranks.append(sc.assign(**ids))
        omissions.append(om.assign(**ids))
    return (
        pd.DataFrame(summary),
        pd.concat(ranks, ignore_index=True),
        pd.concat(omissions, ignore_index=True),
    )


def report(dest, write, extra=None):
    prefix = "" if dest == HERE else "extended/"
    x = pd.read_csv(dest / "projections.csv")
    results = combined(x, extra)
    for key, df in zip(["ordering", "ranks", "omit"], results, strict=True):
        if extra is not None:
            df = df[df.rule.eq("allele")]
            key = "allele_" + key
        publish(prefix + key, df, write)
        if key.endswith("ordering"):
            print(df.drop(columns=["scores", "ties"]).round(4).to_string(index=False))
        if key.endswith("ranks"):
            for (k, r), d in df.groupby(["project", "rule"]):
                print(k, r, " ".join(d.name))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--long", action="store_true")
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    report(HERE / "extended" if args.long else HERE, args.write)
