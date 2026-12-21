"""How sensitive is a choice to the quadrature points or the extra sign?"""

import argparse

import pandas as pd
from scipy.stats import spearmanr

from iteration_scope import local_imports, require_local

with local_imports():
    import second_gene_rank as r
    from second_gene_rank import TISSUE, D, P, publish, read
require_local(r)


def diagnostics(a):
    frames = []
    for k, x in [("all", a), *a.groupby("state")]:
        if (
            not x.minus_wins.between(0, 8).all()
            or not x.joint.between(0, 1 + 1e-5).all()
        ):
            raise ValueError("Invalid branches")
        frames.append(
            {
                "state": k,
                "prompts": len(x),
                "rechecked": x.repeated.sum(),
                "first_negative_max": (x.negative / x.covered).max(),
                "first_covered": x.plus_covered.median(),
                "negative_second": x.minus_wins.sum(),
                "total": 8 * len(x),
                "mean_minus": x["minus"].mean(),
                "median_negative_mass": x.joint.median(),
                "min_negative_mass": x.joint.min(),
                "under_tenth": (x.joint < 0.10).sum(),
                "odd_even_median": x.odd_even.median(),
                "odd_even_min": x.odd_even.min(),
                "median_distinct": x.unique_points.median(),
                "cached_min_cos": pd.to_numeric(x.old_cosine, errors="coerce").min(),
            }
        )
    return pd.DataFrame(frames)


def ordering(ranks):
    records = []
    for panel, t in ranks.groupby("panel"):
        for state in TISSUE:
            for first, last in [
                ("gene", "uncached"),
                ("uncached", "positive"),
                ("positive", "balanced"),
                ("gene", "balanced"),
                ("odd", "even"),
                ("odd", "balanced"),
                ("even", "balanced"),
            ]:
                x, y = [
                    t[t.method.eq(s + "_" + state)]
                    .set_index("parent", verify_integrity=True)
                    .sort_index()
                    for s in (first, last)
                ]
                if (
                    not len(x)
                    or not x.index.equals(y.index)
                    or not x.trial.equals(y.trial)
                    or x.picked.sum() != y.picked.sum()
                ):
                    raise ValueError("Misaligned drugs")
                z = x["rank"] - y["rank"]
                records.append(
                    {
                        "panel": panel,
                        "state": state,
                        "left": first,
                        "right": last,
                        "n": len(x),
                        "rho": spearmanr(x.score, y.score).statistic,
                        "k": x.picked.sum(),
                        "common": (x.picked & y.picked).sum(),
                        "swapped": (~x.picked & y.picked).sum(),
                        "largest_move": z.abs().max(),
                        "mean_move": z.abs().mean(),
                        "added": "|".join(y.drug[~x.picked & y.picked]),
                        "removed": "|".join(x.drug[x.picked & ~y.picked]),
                    }
                )
    return pd.DataFrame(records)


def run(check):
    ranks, _ = r.frozen()
    x = read(P / "diagnostics.csv")
    s = diagnostics(x)
    z = ordering(ranks)
    publish(P / "mass.csv", s, check)
    publish(P / "changes.csv", z, check)
    print(D, int(s.negative_second.iloc[0]), int(s.total.iloc[0]), len(z))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
