"""Check a single RNA plate on separate technical repeats, by chemical family."""

import argparse

import numpy as np
import pandas as pd

from locked_wells import verify
from tables import HERE, emit, frame


def counts(u, a, b, cut):
    first = u[a].to_numpy()
    later = u[b].to_numpy()
    y = later > cut
    pred = first > cut
    m = ~pred & y
    omission = pred & ~y
    return np.column_stack(
        [
            np.ones(len(u)),
            pred,
            y,
            pred & y,
            m,
            omission,
            (pred != y),
            (~y),
            np.abs(first - later),
            (pred == y).astype(int) - (~y).astype(int),
            first,
            later,
            first * later,
            first**2,
            later**2,
        ]
    )


def ratios(arr):
    c = np.atleast_2d(arr)

    def ratio(n, d):
        return np.divide(n, d, out=np.full_like(n, np.nan, dtype=float), where=d > 0)

    n, p, q, r, miss, over, discord, fail, mae, delta, x, y, xy, xx, yy = c.T
    return {
        "accuracy": (n - discord) / n,
        "always_below": fail / n,
        "gain": delta / n,
        "repeat_if_first_above": ratio(r, p),
        "missed_share": ratio(miss, q),
        "specificity": ratio(fail - over, fail),
        "mae": mae / n,
        "correlation": ratio(
            n * xy - x * y,
            np.sqrt(np.maximum((n * xx - x * x) * (n * yy - y * y), 0.0)),
        ),
    }


def statistics(u, group, a, b, cut, label, bootstrap):
    if len(u) == 0:
        return None
    details = counts(u, a, b, cut)
    total = details.sum(0)
    family = pd.Index(sorted(u.family.unique()))
    n = len(family)
    row = {
        "contrast": label,
        "subset": group,
        "families": n,
        "drugs": u.key.nunique(),
        **dict(
            zip(
                [
                    "levels",
                    "first_above",
                    "later_above",
                    "both",
                    "missed",
                    "lost",
                    "discordant",
                ],
                total[:7].astype(int),
                strict=True,
            )
        ),
    }
    for metric, value in ratios(total).items():
        row[metric] = value[0]
    if bootstrap and n >= 10:
        values = np.zeros((n, details.shape[1]))
        np.add.at(values, family.get_indexer(u.family), details)
        rng = np.random.default_rng(20261216)
        # Sample families and carry all drugs and levels with them.
        bag = rng.multinomial(n, np.full(n, 1 / n), size=2000) @ values
        for metric, t in ratios(bag).items():
            clean = t[np.isfinite(t)]
            if len(clean) >= 1900:
                row[metric + "_lo"], row[metric + "_hi"] = np.quantile(
                    clean, [0.025, 0.975]
                )
    return row


def sample(t, root):
    current = frame(root / "exposure_gaps/current.csv")
    a = t[t.role.eq("listed")].merge(
        current[["key", "free_peak_min_uM", "reference", "result"]],
        on="key",
        validate="m:1",
    )
    a["within"] = a.pert_dose.le(a.free_peak_min_uM) & ~a.reference.isin(
        ["none", "total upper bound"]
    )
    a["plate_count"] = np.where(a.plates.eq(2), "two", "three or more")
    return a


def run(folder, check):
    verify(folder)
    q = sample(frame(folder / "levels.csv.gz"), folder.parent)
    cutoff = frame(folder / "cutoffs.csv").set_index("view").cutoff.to_dict()
    repeated = q[q.plates.ge(2)]
    groups = [
        ("all", repeated),
        ("within", repeated[repeated.within]),
        ("two plates", repeated[repeated.plates.eq(2)]),
        ("three or more plates", repeated[repeated.plates.ge(3)]),
        ("includes rejected", repeated[repeated.rejected.notna()]),
        ("no rejected", repeated[repeated.rejected.isna()]),
        ("open", repeated[repeated.result.eq("Too little data") & repeated.within]),
    ]
    for solo, drug in [("drug", "key"), ("family", "family")]:
        groups.extend(
            (solo + " " + str(group), x) for group, x in repeated.groupby(drug)
        )
    rows = []
    for label, k, v in [
        ("direct", "first", "later_direct"),
        ("separate", "first_pg", "later_separate"),
    ]:
        for name, sub in groups:
            row = statistics(
                sub,
                name,
                k,
                v,
                cutoff[label],
                label,
                not name.startswith(("drug ", "family ")),
            )
            if row:
                rows.append(row)
    z = pd.DataFrame(rows)
    local = z.subset.str.startswith(("drug ", "family "))
    emit(folder / "agreement.csv", z[~local], check)
    emit(folder / "by_family.csv.gz", z[local].dropna(axis=1, how="all"), check)
    print(
        z.loc[
            ~local & z.contrast.eq("direct"),
            [
                "subset",
                "families",
                "drugs",
                "levels",
                "first_above",
                "later_above",
                "both",
                "gain",
                "correlation",
            ],
        ]
        .round(3)
        .to_string(index=False)
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    run(HERE, parser.parse_args().check)
