"""Training-only scale correction of locked 64-point generators."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from balance import assess, synthetic
from control_v21 import read, serialized
from diagnose import empirical
from fit_v21 import FOLDS
from inputs import external
from label_lock import file, training_data
from recipe_budget import (
    FULL,
    GREEDY,
    HELD,
    PRIMARY,
    TRAIN,
    distribution,
    equal,
    evaluate,
)
from recipe_fit import ORIGINAL, ROOT, fit
from recipe_lock import lock, path
from v17 import SEEDS, STEPS

MODES = ("original", "spread", "center", "both", "covariance")
RELEASED = "default"


def moments(x, w):
    z, p = distribution(x, w)
    m = p @ z
    d = z - m
    cov = d.T @ (p[:, None] * d)
    return m, cov


def root(mat, *, invert=False):
    a, v = np.linalg.eigh((mat + mat.T) / 2)
    if a[-1] <= 0 or a[0] < -1.0e-10 * a[-1]:
        raise ValueError("Invalid covariance")
    keep = a > 1.0e-12 * a[-1]
    if invert and not keep.all():
        raise ValueError("Singular generated covariance")
    lam = np.zeros_like(a)
    lam[keep] = a[keep] ** (-0.5 if invert else 0.5)
    return (v * lam) @ v.T, int(keep.sum())


def scale(z, measured):
    mu, cov = moments(*measured)
    mean, matrix = moments(z, np.full(len(z), 1 / len(z)))
    before = np.sqrt(np.trace(matrix))
    desired = np.sqrt(np.trace(cov))
    if not 0 < before or not 0 < desired:
        raise ValueError("Undefined scale")
    delta = z - mean
    return mean, mu, delta, before, desired, cov, matrix


def improve(points, training):
    if points.shape != (2, 64, 8) or not np.isfinite(points).all():
        raise ValueError("Invalid prediction")
    estimates = {m: [] for m in MODES}
    stats = []
    for k, (z, t) in enumerate(zip(points.astype(float), training, strict=True)):
        mean, mu, delta, before, desired, cov, matrix = scale(z, t)
        s = desired / before
        w, r = root(cov)
        v, rank = root(matrix, invert=True)
        new = {
            "original": z,
            "spread": mean + delta * s,
            "center": mu + delta,
            "both": mu + delta * s,
            "covariance": mu + delta @ v @ w,
        }
        stats.append(
            {
                "label": k,
                "measured_rank": r,
                "generated_rank": rank,
                "center_error": np.linalg.norm(mu - mean),
                "generated_spread": before,
                "measured_spread": desired,
                "fraction": before / desired,
            }
        )
        for name, q in new.items():
            a, b = moments(q, np.full(len(q), 1 / len(q)))
            np.testing.assert_allclose(
                a,
                mean if name in ("original", "spread") else mu,
                atol=1.0e-10,
                rtol=1.0e-10,
            )
            np.testing.assert_allclose(
                np.trace(b) ** 0.5,
                before if name in ("original", "center") else desired,
                rtol=1.0e-9,
                atol=1.0e-9,
            )
            if name == "covariance":
                np.testing.assert_allclose(b, cov, atol=1.0e-9, rtol=1.0e-9)
            estimates[name].append(q)
    return {m: np.stack(z) for m, z in estimates.items()}, stats


def check_known(seed, test):
    if seed not in SEEDS or test not in ("shift", "null"):
        raise ValueError("Wrong control")
    s = synthetic(test == "shift")
    out = fit(s, RELEASED, seed)
    if out["status"].item() != "completed":
        raise ValueError("Control fit failed")
    points = out[f"support_{STEPS[-1]}"]
    t = np.isin(s.donor, s.train)
    train = empirical(s.coord[t], s.labels[t], s.donor[t])
    truth = np.stack([s.coord[(~t) & (s.labels == k)] for k in (0, 1)])
    original = assess(points, truth)
    old = read(ROOT / "controls.csv")
    selected = old[
        (old.arm == RELEASED)
        & (old.test == test)
        & (old.seed == seed)
        & (old.updates == STEPS[-1])
    ]
    if len(selected) != 1:
        raise ValueError("Incomplete control")
    for name, v in original.items():
        np.testing.assert_allclose(
            selected.iloc[0][name], v, atol=1.0e-12, rtol=1.0e-12, equal_nan=True
        )
    changed, _ = improve(points, train)
    final = assess(changed["spread"], truth)
    for key in ("size", "error", "cosine"):
        np.testing.assert_allclose(
            final[key], original[key], atol=1.0e-10, rtol=1.0e-10, equal_nan=True
        )
    if not (
        1.4 <= final["size"] <= 2.6 and final["cosine"] >= 0.90
        if test == "shift"
        else final["size"] < 0.50
    ):
        raise ValueError("Switched control")
    return pd.DataFrame(
        [dict(seed=seed, test=test, old_energy=original["energy"], **final)]
    )


def generate(cache, source):
    if RELEASED not in lock():
        raise ValueError("Missing fit")
    records = []
    stats = []
    for fold in FOLDS:
        s = training_data(cache, fold)
        t = np.isin(s.donor, s.train)

        def samples(mask, s=s):
            return empirical(s.coord[mask], s.labels[mask], s.donor[mask])

        groups = {TRAIN: samples(t), HELD: samples(~t)}
        for name, x, y, ids in external(source, s):
            if name in groups:
                raise ValueError("Cohort already present")
            groups[name] = empirical(x, y, ids)
        for k in PRIMARY:
            for seed in SEEDS:
                with np.load(
                    (file if k == ORIGINAL else path)(k, fold, seed), allow_pickle=False
                ) as state:
                    if state["training_sha256"].item() != s.signature():
                        raise ValueError("Changed training data")
                    estimates, info = improve(
                        state[f"support_{STEPS[-1]}"], groups[TRAIN]
                    )
                tag = {"fold": fold, "method": k, "seed": seed}
                stats.extend([dict(**tag, **i) for i in info])
                for mode, z in estimates.items():
                    for cohort, truth in groups.items():
                        energy, squared = evaluate(truth, equal(z))
                        records.append(
                            dict(
                                **tag,
                                mode=mode,
                                cohort=cohort,
                                energy=energy,
                                squared=squared,
                            )
                        )
    return pd.DataFrame(records), pd.DataFrame(stats)


def review(records):
    base = read(ROOT / "budget.csv")
    base = base[base.slots.isin([0, 64])]
    prev = base[base.method.isin(PRIMARY)]
    cols = ["method", "seed", "fold", "cohort"]
    if (
        set(records["mode"]) != set(MODES)
        or not np.isfinite(records[["energy", "squared"]]).all().all()
        or records.duplicated([*cols, "mode"]).any()
    ):
        raise ValueError("Invalid adjustment results")
    for mode, x in records.groupby("mode"):
        before = (
            prev
            if mode in ("original", "spread")
            else base[base.method.isin([m + " centered" for m in PRIMARY])].copy()
        )
        if before is not prev:
            before["method"] = before.method.str.removesuffix(" centered")
        z = x.merge(before, on=cols, suffixes=("", "_old"), validate="1:1")
        if len(x) != len(prev) or len(z) != len(prev):
            raise ValueError("Incomplete scores")
        np.testing.assert_allclose(z.squared, z.squared_old, atol=1.0e-10, rtol=1.0e-10)
        if mode in ("original", "center"):
            np.testing.assert_allclose(
                z.energy, z.energy_old, atol=1.0e-11, rtol=1.0e-11
            )
    grouped = records.groupby(["cohort", "method", "mode", "fold"], as_index=False)[
        ["energy", "squared"]
    ].mean()
    summaries = []
    tests = []
    for (c, m), frame in grouped.groupby(["cohort", "method"]):
        val = frame.pivot(index="fold", columns="mode", values="energy")
        orig = val.original
        for mode in MODES:
            fit = val[mode]
            scores = (
                frame[frame["mode"].eq(mode)].set_index("fold").sort_index().squared
            )
            summaries.append(
                {
                    "cohort": c,
                    "method": m,
                    "mode": mode,
                    "energy": fit.mean(),
                    "gap_rms": np.sqrt(scores.mean()),
                }
            )
            if c == TRAIN or mode == "original":
                continue
            for control in ("original", FULL, GREEDY):
                ref = (
                    base[base.cohort.eq(c) & base.method.eq(control)]
                    .set_index("fold")
                    .sort_index()
                )
                v = orig if control == "original" else ref.energy
                if not v.index.equals(fit.index):
                    raise ValueError("Misaligned splits")
                change = v - fit
                wins = int((change > 1.0e-12).sum())
                better = bool(change.mean() > 1.0e-12 and (c != HELD or wins >= 2))
                gain = np.nan
                lower = False
                if control != "original":
                    g = ref.squared - scores
                    gain = g.mean()
                    lower = bool(
                        gain > 1.0e-12 and (c != HELD or int((g > 1.0e-12).sum()) >= 2)
                    )
                tests.append(
                    {
                        "cohort": c,
                        "method": m,
                        "mode": mode,
                        "reference": control,
                        "energy_gain": change.mean(),
                        "energy_wins": wins,
                        "energy_better": better,
                        "squared_gain": gain,
                        "lower_gap": lower,
                    }
                )
    agg = pd.DataFrame(tests)
    decisions = []
    for (m, mode), d in agg.groupby(["method", "mode"]):
        improved = d[d.reference.eq("original")].energy_better.all()
        replacement = (
            d.energy_better.all() and d[~d.reference.eq("original")].lower_gap.all()
        )
        decisions.append(
            {
                "method": m,
                "mode": mode,
                "improvement": improved,
                "replacement": replacement,
            }
        )
    return pd.DataFrame(summaries), agg, pd.DataFrame(decisions)


def check_fits(tab):
    if (
        not np.isfinite(
            tab[
                [
                    "measured_rank",
                    "generated_rank",
                    "center_error",
                    "generated_spread",
                    "measured_spread",
                    "fraction",
                ]
            ]
        )
        .all()
        .all()
        or not tab.center_error.ge(0).all()
        or len(tab) != 24
        or tab.duplicated(["fold", "method", "seed", "label"]).any()
        or set(tab.fold) != set(FOLDS)
        or set(tab.label) != {0, 1}
        or set(tab.seed) != set(SEEDS)
        or set(tab.method) != set(PRIMARY)
        or not tab.generated_rank.eq(8).all()
        or not tab.measured_rank.between(1, 8).all()
        or not tab.measured_spread.gt(0).all()
        or not tab.generated_spread.gt(0).all()
    ):
        raise ValueError("Invalid training statistics")
    np.testing.assert_allclose(
        tab.generated_spread / tab.measured_spread, tab.fraction, rtol=1.0e-12
    )


def validate_controls(rows):
    cols = ["seed", "test"]
    keys = [(s, t) for t in ("shift", "null") for s in SEEDS]
    if (
        list(rows[cols].itertuples(index=False, name=None)) != keys
        or not np.isfinite(rows[["size", "old_energy", "energy", "error", "expected"]])
        .all()
        .all()
        or not rows[["size", "old_energy", "energy", "error"]].ge(0).all().all()
    ):
        raise ValueError("Missing control or invalid number")
    old = read(ROOT / "controls.csv")
    base = (
        old[(old.arm == RELEASED) & (old.updates == STEPS[-1])]
        .set_index(cols)
        .loc[keys]
    )
    rows = rows.set_index(cols)
    for col in ("size", "expected", "cosine", "error", "old_energy"):
        v = base["energy" if col == "old_energy" else col]
        if not np.allclose(rows[col], v, atol=1.0e-10, rtol=1.0e-10, equal_nan=True):
            raise ValueError("Changed control " + col)
    if (
        not rows.xs("shift", level="test")["size"].between(1.4, 2.6).all()
        or not rows.xs("shift", level="test").cosine.between(0.9, 1.000001).all()
        or not rows.xs("null", level="test")["size"].lt(0.5).all()
        or not rows.xs("null", level="test").cosine.isna().all()
    ):
        raise ValueError("Control failed")


def run(cache, source, check):
    validate_controls(read(ROOT / "spread_controls.csv"))
    if cache is not None and source is not None:
        records, stats = generate(cache, source)
    elif check and cache is None and source is None:
        records, stats = [read(ROOT / (k + ".csv")) for k in ("correction", "spread")]
    else:
        raise ValueError("Missing source or cache")
    check_fits(stats)
    summary, tests, result = review(records)
    for name, t in (
        ("correction", records),
        ("spread", stats),
        ("changed", summary),
        ("effects", tests),
        ("decisions", result),
    ):
        f = ROOT / (name + ".csv")
        if check:
            if serialized(t) != f.read_bytes():
                raise ValueError("Changed " + name)
        else:
            f.write_bytes(serialized(t))
    print(result.to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("cache", type=Path, nargs="?")
    cli.add_argument("source", type=Path, nargs="?")
    cli.add_argument("--check", action="store_true")
    cli.add_argument("--control", choices=("shift", "null"))
    cli.add_argument("--seed", type=int, choices=SEEDS)
    cli.add_argument("--folder", type=Path)
    a = cli.parse_args()
    if a.control and a.folder and a.seed:
        a.folder.mkdir(parents=True, exist_ok=True)
        one = check_known(a.seed, a.control)
        with (a.folder / f"{a.control}-{a.seed}.csv").open("xb") as out:
            out.write(serialized(one))
        print(a.seed, a.control, "pass", flush=True)
    elif a.folder and not a.control and not a.seed:
        rows = pd.concat(
            [
                read(a.folder / f"{test}-{seed}.csv")
                for test in ("shift", "null")
                for seed in SEEDS
            ],
            ignore_index=True,
        )
        validate_controls(rows)
        out = ROOT / "spread_controls.csv"
        if a.check:
            if out.read_bytes() != serialized(rows):
                raise ValueError("Changed corrected controls")
        else:
            out.write_bytes(serialized(rows))
    elif a.control or a.seed:
        cli.error("Use --folder to record the check")
    else:
        run(a.cache, a.source, a.check)
