"""External donor check using the fixed PsychAD projections without centering on Seattle."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

import label_lock as ll
import label_score as old
import seattle_data as data
from control_v21 import read, serialized
from diagnose import centers, empirical, measure, mix
from inputs import donors, folds
from projection import projection
from score_v21 import BASE, ERRORS, labelled
from v17 import HERE, SEEDS, STEPS

REFERENCE = (*BASE, "v21 separate")
METHODS = (*ERRORS, "contrast_cosine")
SEED = 20261219
REPS = 2000
FINAL = STEPS[-1]
REGISTERED = tuple(data.GROUPS)


def weights(metadata, group, n=REPS):
    """Row zero is observed. Resample donor identities within each stratum."""
    if group not in REGISTERED or not metadata.index.is_unique:
        raise ValueError("Unknown contrast or duplicate donor")
    if not metadata.label.isin([0, 1]).all() or not metadata[group].all():
        raise ValueError("Unregistered donor")
    rng = np.random.default_rng(SEED)
    w = np.zeros((2, n + 1, len(metadata)))
    sex = metadata.sex.to_numpy()
    label = metadata.label.to_numpy()
    for k in range(2):
        if (label == k).sum() < 5:
            raise ValueError("Group too small")
        strata = (
            [sex == s for s in ("female", "male")]
            if group == REGISTERED[-1]
            else [np.ones(len(sex), bool)]
        )
        for mask in strata:
            where = (label == k) & mask
            count = int(where.sum())
            if count == 0:
                raise ValueError("Missing sex stratum")
            probs = np.full(count, 1 / count)
            w[k, 0, where] = probs / len(strata)
            w[k, 1:][:, where] = (
                rng.multinomial(count, probs, size=n) / count / len(strata)
            )
    if not np.allclose(w.sum(axis=2), 1) or any(
        w[k, :, label != k].any() for k in (0, 1)
    ):
        raise ValueError("Unbalanced resample")
    return w


def project(frame, symbols, mean, dual):
    if (
        not frame.columns.is_unique
        or not frame.index.is_unique
        or len(set(symbols)) != 256
    ):
        raise ValueError("Unexpected genes or duplicate donors")
    missing = ~pd.Index(symbols).isin(frame.columns)
    if missing.mean() > 0.05:
        raise ValueError("Missing >5% of fitted genes")
    x = frame.reindex(columns=symbols).to_numpy(float)
    if not np.isfinite(x[:, ~missing]).all() or not np.isfinite(mean).all():
        raise ValueError("Invalid projection")
    x[:, missing] = mean[missing]
    return (x - mean) @ dual, int(missing.sum())


def matrices(folder, cache):
    x, y, _, _ = donors(folder)
    for name, train, test in folds(folder):
        space = ll.training_data(cache, name)
        genes, mean, dual = projection(x, np.arange(len(y)), train)
        coords = ((x.loc[:, genes].to_numpy(float) - mean) @ dual).astype(np.float32)
        for a, b in [
            (space.genes, genes),
            (space.dual, dual),
            (space.train, train),
            (space.test, test),
            (space.coord, coords),
            (space.labels, y),
        ]:
            np.testing.assert_array_equal(a, b)
        yield space, mean


def forecast(space, active):
    inside = np.isin(space.donor, space.train)
    ref = empirical(space.coord[inside], space.labels[inside], space.donor[inside])
    yield REFERENCE[0], 0, 0, ref
    yield REFERENCE[1], 0, 0, [mix(ref)] * 2
    for method in [*REFERENCE[2:], *active]:
        for seed in SEEDS:
            if method in REFERENCE[2:4]:
                f = (
                    HERE
                    / ("fit" if method == REFERENCE[2] else "independent")
                    / f"{space.name}-{seed}.npz"
                )
            elif method == REFERENCE[-1]:
                f = ll.prev.OUT / f"separate-{space.name}-{seed}.npz"
            else:
                f = ll.file(method, space.name, seed)
            with np.load(f, allow_pickle=False) as t:
                if (
                    t["training_sha256"].item() != space.signature()
                    or t["seed"].item() != seed
                ):
                    raise ValueError("Changed projection")
                for n in STEPS:
                    yield method, seed, n, labelled(t[f"support_{n}"])


def metrics(x, w, prediction):
    """Exact paired bootstrap using linearity of donor-weighted expectations."""
    if (
        not np.isfinite(x).all()
        or w.shape[2] != len(x)
        or w.shape[0] != 2
        or not np.allclose(w.sum(axis=2), 1)
        or (w < 0).any()
        or not np.isfinite(w).all()
    ):
        raise ValueError("Invalid samples")
    observed = (w[1] - w[0]) @ x
    size = np.linalg.norm(observed, axis=1)
    est = centers(prediction)
    delta = est[1] - est[0]
    den = np.linalg.norm(delta)
    result = {
        "contrast_error": np.linalg.norm(observed - delta, axis=1),
        "contrast_cosine": np.divide(
            observed @ delta,
            size * den,
            out=np.full(len(size), np.nan),
            where=(size > 1e-12) & (den > 1e-10),
        ),
    }
    score = []
    for k, (z, mass) in enumerate(prediction):
        if not np.isclose(mass.sum(), 1.0) or (mass < 0).any():
            raise ValueError("Invalid prediction weights")
        score.append(w[k] @ (cdist(x, z) @ mass) - 0.5 * (mass @ cdist(z, z) @ mass))
    result["energy"] = np.mean(score, axis=0)
    # Use the established implementation independently on the observed donors.
    truth = [(x, w[k, 0]) for k in (0, 1)]
    expected = measure(truth, prediction)
    for key, v in result.items():
        np.testing.assert_allclose(
            v[0], expected[key], atol=2e-12, rtol=0, equal_nan=True
        )
    return result


def interval(v):
    if np.isnan(v).all():
        return {"value": np.nan, "lo": np.nan, "hi": np.nan, "draws": 0}
    if not np.isfinite(v).all() or len(v) != REPS + 1:
        raise ValueError("Incomplete external resampling")
    a, b = np.quantile(v[1:], [0.025, 0.975])
    return {"value": v[0], "lo": a, "hi": b, "draws": REPS}


def average_once(rows):
    # Do not resample or sum folds as though they included different people.
    if len(rows) != len(ll.prev.FOLDS):
        raise ValueError("Incomplete projections")
    return np.mean(rows, axis=0)


def summarize(scores, active, internal):
    summaries = []
    contrasts = []
    estimates = {}
    for (panel, method, n, metric), by_fold in scores.items():
        if set(by_fold) != set(ll.prev.FOLDS) or any(
            set(arms) != (set(SEEDS) if n else {0}) for arms in by_fold.values()
        ):
            raise ValueError("Incomplete donor predictions")
        v = average_once(
            [np.mean(list(arms.values()), axis=0) for arms in by_fold.values()]
        )
        summaries.append(
            {
                "panel": panel,
                "method": method,
                "updates": n,
                "metric": metric,
                **interval(v),
            }
        )
        if n in (0, FINAL):
            estimates[panel, method, metric] = v
    decisions = []
    for method in active:
        within = internal[internal.method.eq(method) & internal.cohort.eq("held_out")]
        if len(within) != 2 * len(REFERENCE):
            raise ValueError("Missing internal comparison")
        positive, paired, cosine = True, True, True
        for panel in REGISTERED:
            key = (panel, method, "contrast_cosine")
            if key not in estimates:
                cosine = False
                if panel == REGISTERED[0]:
                    raise ValueError("Missing primary contrast")
                continue
            cosine &= estimates[key][0] > 0
            for metric in ERRORS:
                for base in REFERENCE:
                    v = (
                        estimates[panel, base, metric]
                        - estimates[panel, method, metric]
                    )
                    row = {
                        "panel": panel,
                        "method": method,
                        "metric": metric,
                        "reference": base,
                        **interval(v),
                    }
                    contrasts.append(row)
                    if panel == REGISTERED[0]:
                        positive &= v[0] > 0
                        if base == REFERENCE[0]:
                            paired &= row["lo"] > 0
        passed = within.passes.all() and positive
        decisions.append(
            {
                "method": method,
                "internal": within.passes.all(),
                "external": positive,
                "both": passed,
                "positive_lower": paired,
                "direction": cosine,
                "reproducible": passed and paired and cosine,
            }
        )
    return {
        "summary": pd.DataFrame(summaries),
        "reductions": pd.DataFrame(contrasts),
        "decisions": pd.DataFrame(decisions),
    }


def collect(folder, cache, source):
    # No access to the held responses until the full three-fold locks pass.
    active = ll.lock()
    if not active:
        raise ValueError("No eligible model")
    tables = old.collect(cache, source)
    for key, t in tables.items():
        pd.testing.assert_frame_equal(
            t, read(ll.ROOT / (key + ".csv")), check_exact=True
        )
    matrix, meta = data.prepare(folder, True)
    if not matrix.index.equals(meta.index):
        raise ValueError("Changed donor order")
    panels = {}
    eligibility = []
    for group in REGISTERED:
        q = meta[meta[group]]
        counts = q.label.value_counts().reindex([0, 1], fill_value=0)
        ok = counts.min() >= 5 and (
            group != REGISTERED[-1] or q.groupby(["label", "sex"]).ngroups == 4
        )
        eligibility.append(
            {"panel": group, "controls": counts[0], "cases": counts[1], "included": ok}
        )
        if ok:
            panels[group] = (meta[group].to_numpy(), weights(q, group))
    if REGISTERED[0] not in panels:
        raise ValueError("Too few external donors")
    rows = []
    missing = []
    observations = defaultdict(lambda: defaultdict(dict))
    for space, mean in matrices(source, cache):
        coords, n = project(matrix, space.genes, mean, space.dual)
        missing.append(
            {"fold": space.name, "symbol_count": len(space.genes), "absent": n}
        )
        for method, seed, updates, pred in forecast(space, active):
            for group, (mask, w) in panels.items():
                results = metrics(coords[mask], w, pred)
                for metric, v in results.items():
                    if seed in observations[group, method, updates, metric][space.name]:
                        raise ValueError("Duplicate projection")
                    observations[group, method, updates, metric][space.name][seed] = v
                rows.append(
                    {
                        "panel": group,
                        "method": method,
                        "fold": space.name,
                        "seed": seed,
                        "updates": updates,
                        **{k: v[0] for k, v in results.items()},
                    }
                )
    summary = summarize(observations, active, tables["tests"])
    return {
        **summary,
        "panels": pd.DataFrame(eligibility),
        "genes": pd.DataFrame(missing),
        "scores": pd.DataFrame(rows),
    }


def run(tables, check):
    for k, t in tables.items():
        out = data.ROOT / (k + ".csv")
        if check:
            if out.read_bytes() != serialized(t):
                raise ValueError("Changed Seattle summary")
        else:
            out.write_bytes(serialized(t))
    print(tables["decisions"].to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("cache", type=Path)
    p.add_argument("source", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(collect(args.folder, args.cache, args.source), args.check)
