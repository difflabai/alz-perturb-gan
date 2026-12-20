"""Where do 64 generated points lose accuracy? Compare matching output budgets."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

from control_v21 import read, serialized
from diagnose import centers, empirical
from fit_v21 import FOLDS
from inputs import external
from label_fit import ROOT as MIXED
from label_lock import file, training_data
from recipe_fit import ORIGINAL, ROOT
from recipe_lock import lock, path
from v17 import SEEDS, STEPS

LIMITS = (8, 16, 32, 64)
TRAIN = "train"
HELD = "held_out"
FULL = "measured"
RAND = "random"
GREEDY = "selected"
PRIMARY = (ORIGINAL, "default")
SINGLE = (FULL, RAND, GREEDY)
ARMS = (*PRIMARY, *(k + " centered" for k in PRIMARY))
MEASURES = ("energy", "squared")
KEY = ["cohort", "method", "slots"]


def distribution(x, w):
    y = np.asarray(x, float)
    v = np.asarray(w, float)
    if (
        y.ndim != 2
        or len(y) == 0
        or v.shape != (len(y),)
        or not np.isfinite(y).all()
        or not np.isfinite(v).all()
        or v.min() < 0
        or abs(v.sum() - 1) > 1e-10
    ):
        raise ValueError("Expected normalized distribution")
    return y, v


def equal(z):
    if len(z) != 2 or z[0].shape != z[1].shape:
        raise ValueError("Both labels required")
    return [distribution(x, np.full(len(x), 1 / len(x))) for x in z]


def greedy(x, w, n):
    """Add one point at a time to minimize training energy score at the new size."""
    points, v = distribution(x, w)
    if not isinstance(n, int) or n < 1:
        raise ValueError("Invalid budget")
    mat = cdist(points, points)
    cost = mat @ v
    distances = np.zeros(len(v))
    picks = []
    for j in range(1, n + 1):
        choice = int(np.argmin(j * cost - distances))
        picks.append(choice)
        distances += mat[:, choice]
    return points[picks]


def pair_cost(q):
    return np.mean([w @ cdist(z, z) @ w for z, w in q])


def variance(z, w):
    r = z - w @ z
    return w @ (r * r).sum(1)


def evaluate(truth, q, pair=None):
    if pair is None:
        pair = pair_cost(q)
    cross = np.mean(
        [w @ cdist(x, z) @ p for (x, w), (z, p) in zip(truth, q, strict=True)]
    )
    mu = centers(truth) - centers(q)
    return float(cross - pair / 2), float(np.sum((mu[1] - mu[0]) ** 2))


def expected(base, q, k, *, paired):
    """Expected energy score and squared label-gap error over draws or subsets.

    Random observations are independent within and across labels. Particle
    subsets are simple random samples of *paired rows* without replacement.
    """
    if not isinstance(k, int) or k <= 0 or len(q) != 2:
        raise ValueError("Invalid number of rows or classes")
    if paired:
        n = len(q[0][0])
        if (
            n < 2
            or k > n
            or any(
                len(z) != n or not np.allclose(w, 1 / n, rtol=0, atol=1.0e-13)
                for z, w in q
            )
        ):
            raise ValueError("Require paired, equal-mass, complete support")
        factor = (n - k) / (k * (n - 1))
        var = variance(q[1][0] - q[0][0], q[0][1])
    else:
        factor = 1 / k
        var = sum(variance(x, w) for x, w in q)
    # The expected between-prediction distance term is multiplied by
    # 1 - factor. The held cross term is unchanged.
    return base[0] + factor * pair_cost(q) / 2, base[1] + factor * var


def calibrated(points, target):
    raw = np.asarray(points, float)
    if (
        raw.shape != (2, 64, 8)
        or target.shape != (2, 8)
        or not np.isfinite(raw).all()
        or not np.isfinite(target).all()
    ):
        raise ValueError("Invalid calibration")
    return raw + (target - raw.mean(axis=1))[:, None, :]


def measures(training, groups, models):
    mu = centers(training)
    chosen = np.stack([greedy(x, w, max(LIMITS)) for x, w in training])
    for cohort, truth in [(TRAIN, training), *groups.items()]:
        base = evaluate(truth, training)
        yield cohort, FULL, 0, 0, base
        for n in LIMITS:
            yield cohort, RAND, 0, n, expected(base, training, n, paired=False)
            yield cohort, GREEDY, 0, n, evaluate(truth, equal(chosen[:, :n]))
        for (method, seed), points in models.items():
            for corrected in (False, True):
                name = method + (" centered" if corrected else "")
                z = calibrated(points, mu) if corrected else points
                support = equal(z)
                main = evaluate(truth, support)
                if corrected and not np.isclose(
                    main[1], base[1], atol=1.0e-11, rtol=1.0e-11
                ):
                    raise ValueError("Correction changed the measured gap")
                for n in LIMITS:
                    yield cohort, name, seed, n, expected(main, support, n, paired=True)


def collect(cache, source):
    if "default" not in lock():
        raise ValueError("Default not qualified")
    records = []
    for fold in FOLDS:
        sp = training_data(cache, fold)
        keep = np.isin(sp.donor, sp.train)
        training = empirical(sp.coord[keep], sp.labels[keep], sp.donor[keep])
        tests = {HELD: empirical(sp.coord[~keep], sp.labels[~keep], sp.donor[~keep])}
        for k, x, y, ids in external(source, sp):
            if k in (TRAIN, *tests):
                raise ValueError("Ambiguous test cohort")
            tests[k] = empirical(x, y, ids)
        models = {}
        for m in PRIMARY:
            for seed in SEEDS:
                fn = (file if m == ORIGINAL else path)(m, fold, seed)
                with np.load(fn, allow_pickle=False) as state:
                    if state["training_sha256"].item() != sp.signature():
                        raise ValueError("Changed training input")
                    models[m, seed] = state[f"support_{STEPS[-1]}"].astype(float)
        for cohort, method, seed, size, (energy, sq) in measures(
            training, tests, models
        ):
            records.append(
                {
                    "cohort": cohort,
                    "fold": fold,
                    "method": method,
                    "seed": seed,
                    "slots": size,
                    "energy": energy,
                    "squared": sq,
                }
            )
    return pd.DataFrame(records)


def controls(rows):
    seeds = (*SEEDS,)
    design = {
        (FULL, 0, 0),
        *((k, 0, n) for k in (RAND, GREEDY) for n in LIMITS),
        *((k, s, n) for k in ARMS for s in seeds for n in LIMITS),
    }
    x = read(MIXED / "scores.csv")
    cohort = set(x.cohort) | {TRAIN}
    if (
        set(rows.cohort) != cohort
        or rows.duplicated([*KEY, "fold", "seed"]).any()
        or set(rows.fold) != set(FOLDS)
        or not np.isfinite(rows[list(MEASURES)]).all().all()
        or (rows[list(MEASURES)] < 0).any().any()
    ):
        raise ValueError("Invalid cohorts, support or errors")
    if rows.groupby(["cohort", "fold"]).ngroups != len(cohort) * len(FOLDS):
        raise ValueError("Missing split")
    for (co, fold), t in rows.groupby(["cohort", "fold"]):
        if (
            set(t[["method", "seed", "slots"]].itertuples(index=False, name=None))
            != design
        ):
            raise ValueError("Missing or repeated arm")
        b = t.loc[t.method.eq(FULL)].iloc[0]
        if co == TRAIN and (
            abs(b.squared) > 1.0e-12 or (t.energy < b.energy - 1.0e-11).any()
        ):
            raise ValueError("Reference is not optimal on training")
        if not np.allclose(
            t.loc[(t.slots == 64) & t.method.str.endswith(" centered"), "squared"],
            b.squared,
            rtol=1.0e-10,
            atol=1.0e-10,
        ):
            raise ValueError("Uncalibrated mean")
    # The full budget and unrestricted reference must give exactly the
    # previous decisions to numerical tolerance, including every seed.
    prev = pd.concat([x, read(ROOT / "scores.csv")], ignore_index=True)
    ref = prev[
        prev.method.isin(["empirical", *PRIMARY]) & prev.updates.isin([0, STEPS[-1]])
    ].copy()
    ref["method"] = ref.method.replace({"empirical": FULL})
    obs = rows[
        (rows.cohort != TRAIN)
        & (rows.method.isin([FULL, *PRIMARY]))
        & rows.slots.isin([0, 64])
    ]
    both = obs.merge(
        ref,
        on=["cohort", "fold", "method", "seed"],
        validate="1:1",
        suffixes=("_new", ""),
    )
    if len(both) != len(ref) or len(obs) != len(ref):
        raise ValueError("Lost historical comparison")
    np.testing.assert_allclose(both.energy_new, both.energy, atol=1.0e-12, rtol=1.0e-12)
    np.testing.assert_allclose(
        np.sqrt(both.squared), both.contrast_error, atol=1.0e-11, rtol=1.0e-11
    )


def summarize(rows):
    controls(rows)
    v = rows.groupby(KEY + ["fold"], as_index=False)[list(MEASURES)].mean()
    avg = v.groupby(KEY, as_index=False)[list(MEASURES)].mean()
    avg["gap_rms"] = np.sqrt(avg.squared)
    ref = avg[avg.method.eq(FULL)].set_index("cohort", verify_integrity=True)
    avg["energy_excess"] = avg.energy - avg.cohort.map(ref.energy)
    train = (
        avg[avg.cohort.eq(TRAIN)]
        .set_index(["method", "slots"], verify_integrity=True)
        .energy_excess
    )
    avg["training_excess"] = [
        train.loc[m, n] for m, n in zip(avg.method, avg.slots, strict=True)
    ]
    avg["remainder"] = avg.energy_excess - avg.training_excess
    decisions = []
    for c, q in v[(v.cohort != TRAIN) & v.slots.eq(64)].groupby("cohort"):
        for metric in MEASURES:
            wide = q.pivot(index="fold", columns="method", values=metric)
            for method in PRIMARY:
                for base in (GREEDY, RAND):
                    gain = wide[base] - wide[method]
                    wins = int((gain > 0).sum())
                    decisions.append(
                        {
                            "cohort": c,
                            "metric": metric,
                            "method": method,
                            "reference": base,
                            "reduction": gain.mean(),
                            "wins": wins,
                            "passes": bool(
                                gain.mean() > 0 and (c != HELD or wins >= 2)
                            ),
                        }
                    )
    return avg, pd.DataFrame(decisions)


def run(rows, check):
    summary, tests = summarize(rows)
    for n, t in (("budget", rows), ("sizes", summary), ("competition", tests)):
        p = ROOT / (n + ".csv")
        if check:
            if p.read_bytes() != serialized(t):
                raise ValueError("Changed " + n)
        else:
            p.write_bytes(serialized(t))
    print("64-row advantage", tests.groupby("method").passes.all().to_dict())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path, nargs="?")
    p.add_argument("source", type=Path, nargs="?")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.cache and a.source:
        run(collect(a.cache, a.source), a.check)
    elif a.check and not a.cache and not a.source:
        run(read(ROOT / "budget.csv"), True)
    else:
        p.error("Specify --check for a public replay or two source paths")
