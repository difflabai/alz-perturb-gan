"""Person-level tests on the common gene panel and in the age-balanced subset."""

import argparse
from collections import defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import age_fit as af
import label_lock as ll
import score_v21 as prior
import seattle_score as ss
import shared_data as sd
import shared_fit as sf
from control_v21 import serialized
from diagnose import empirical, measure, mix, norm
from v17 import SEEDS, STEPS

OLD = "original"
NEW = "shared"
HELD = "PsychAD"
OTHER = "Seattle"
MEAS = "all donors"
AGE = "age only"
MATCH = "age and sex"
POOL = "pooled"
NET = "unweighted v21"
BAL = "balanced v21"
COMPS = (MEAS, AGE, MATCH, POOL)
METHODS = (*COMPS, NET, BAL)


def forecasts(space, active):
    take = np.isin(space.donor, space.train)
    a = empirical(space.coord[take], space.labels[take], space.donor[take])
    yield ss.REFERENCE[0], 0, 0, a
    yield ss.REFERENCE[1], 0, 0, [mix(a)] * 2
    for arm in active:
        for seed in SEEDS:
            with np.load(sf.path(arm, space.name, seed), allow_pickle=False) as f:
                if (
                    f["training_sha256"].item() != space.signature()
                    or f["seed"].item() != seed
                ):
                    raise ValueError("Different fitted model")
                for n in STEPS:
                    yield arm, seed, n, prior.labelled(f[f"support_{n}"])


def held(space, method, seed, updates, pred):
    test = np.isin(space.donor, space.test)
    ref = empirical(space.coord[test], space.labels[test], space.donor[test])
    return {
        "fold": space.name,
        "method": method,
        "seed": seed,
        "updates": updates,
        "cohort": "held_out",
        **measure(ref, pred),
    }


def ordinary(spaces, external, meta, complete):
    active = tuple(k for k in complete if k != sf.OLDER)
    if not set(sf.BASE) <= set(active):
        raise ValueError("Cannot apply rule without all comparators")
    panels = {}
    for k in ss.REGISTERED:
        t = meta[meta[k]]
        if (t.label.eq(1).sum(), t.label.eq(0).sum()) != {
            "consensus": (21, 32),
            "pathology": (18, 15),
            af.OLDER: (18, 30),
        }[k]:
            raise ValueError("Changing test population")
        panels[k] = meta[k].to_numpy(), ss.weights(t, k)
    observed = defaultdict(lambda: defaultdict(dict))
    inside = []
    outside = []
    for sp, mean, _ in spaces:
        x, n = ss.project(external, sp.genes, mean, sp.dual)
        if n or not external.index.equals(meta.index):
            raise ValueError("Missing measurements or changed people")
        for method, seed, steps, estimate in forecasts(sp, active):
            inside.append(held(sp, method, seed, steps, estimate))
            for k, (mask, w) in panels.items():
                v = ss.metrics(x[mask], w, estimate)
                for metric, a in v.items():
                    if seed in observed[k, method, steps, metric][sp.name]:
                        raise ValueError("Duplicate result")
                    observed[k, method, steps, metric][sp.name][seed] = a
                record = {
                    "panel": k,
                    "method": method,
                    "fold": sp.name,
                    "seed": seed,
                    "updates": steps,
                    "seen": int(mask.sum()),
                    "measured_genes": len(sp.genes),
                }
                record.update(measure([(x[mask], w[j, 0]) for j in (0, 1)], estimate))
                outside.append(record)
    frame = pd.DataFrame(inside)
    arms = tuple(k for k in ll.ARMS if k in active)
    with patch.object(prior, "BASE", ss.REFERENCE):
        internal = prior.comparison(frame, arms)
    info = ss.summarize(observed, arms, internal)
    s = info["summary"]
    measured = s[
        (s.metric == "contrast_cosine") & (s.method == ss.REFERENCE[0])
    ].set_index("panel")
    if set(measured.index) != set(ss.REGISTERED):
        raise ValueError("Missing sensitivity")
    v = measured.value.gt(0).all() and measured.loc[ss.REGISTERED[0], "lo"] > 0
    print(
        "Positive reference throughout and primary lower bound above zero",
        v,
        flush=True,
    )
    print(measured[["value", "lo", "hi"]].to_string(), flush=True)
    table = pd.DataFrame(outside)
    # Agreement with the independently tabulated point estimates.
    for group in (frame, table):
        if (
            not np.isfinite(group[[*ss.ERRORS, "predicted_size", "observed_size"]])
            .all()
            .all()
        ):
            raise ValueError("Nonfinite errors")
    a = table.groupby(["panel", "method", "updates"])[list(ss.METHODS)].mean()
    for r in s.itertuples():
        np.testing.assert_allclose(
            a.loc[(r.panel, r.method, r.updates), r.metric],
            r.value,
            rtol=0,
            atol=1e-12,
            equal_nan=True,
        )
    print(info["decisions"].to_string(index=False), flush=True)
    return {"held": frame, "internal": internal, "scores": table, **info}


def balanced_draws(meta, seed, n=ss.REPS):
    if (
        not meta[af.OLDER].all()
        or not meta.index.is_unique
        or set(meta.sex) != set(af.SEX)
        or set(meta.label) != {0, 1}
    ):
        raise ValueError("Wrong population")
    rng = np.random.default_rng(seed)
    w = np.zeros((2, n + 1, len(meta)), float)
    for k in (0, 1):
        for sex in af.SEX:
            subset = meta.label.eq(k).to_numpy() & meta.sex.eq(sex).to_numpy()
            if not subset.any():
                raise ValueError("Empty group")
            c = int(subset.sum())
            p = np.full(c, 1 / c)
            w[k, 0, subset] = p / 2
            w[k, 1:][:, subset] = rng.multinomial(c, p, size=n) / c / 2
    if not np.allclose(w.sum(axis=2), 1):
        raise ValueError("Weights must sum to 1")
    return w


def subset(meta, ids):
    m = meta.loc[ids]
    return m[m[af.OLDER]].sort_index()


def weights_report(meta, fold, stage):
    w = balanced_draws(meta, ss.SEED, 0)
    for k in (0, 1):
        t = meta[meta.label.eq(k)]
        yield {
            "fold": fold,
            "set": stage,
            "group": k,
            "donors": len(t),
            "effective": 1.0 / np.square(w[k, 0]).sum(),
            "women": int(t.sex.eq("female").sum()),
            "men": int(t.sex.eq("male").sum()),
        }


def references(space, meta):
    x = space.coord.astype(float)
    tr = space.train
    keep = subset(meta, tr)
    idx = keep.index.to_numpy()
    w = balanced_draws(keep, ss.SEED, 0)
    a = empirical(x[tr], space.labels[tr], tr)
    b = empirical(x[idx], space.labels[idx], idx)
    c = [(x[idx], w[k, 0]) for k in (0, 1)]
    return {MEAS: a, AGE: b, MATCH: c, POOL: [mix(c)] * 2}


def older_networks(variant, space, meta):
    for label in (NET, BAL):
        for seed in SEEDS:
            if variant == NEW:
                f = sf.path(af.ARM if label == NET else sf.OLDER, space.name, seed)
            elif variant == OLD:
                f = (
                    ll.file(af.ARM, space.name, seed)
                    if label == NET
                    else af.path(space.name, seed)
                )
            else:
                raise ValueError("Unregistered representation")
            with np.load(f, allow_pickle=False) as model:
                if (
                    model["training_sha256"].item() != space.signature()
                    or model["seed"].item() != seed
                    or model["status"].item() != "completed"
                    or (
                        label == BAL
                        and model["sample_sha256"].item()
                        != af.sample_id(af.strata(space, meta))
                    )
                ):
                    raise ValueError("Wrong reference donor group")
                for n in STEPS:
                    yield label, seed, n, prior.labelled(model[f"support_{n}"])


def summarize_age(data):
    summary = []
    changes = []
    final = {}
    for (variant, study, label, steps, metric), est in data.items():
        if set(est) != set(sf.FOLDS) or any(
            set(a) != (set(SEEDS) if steps else {0}) for a in est.values()
        ):
            raise ValueError("Missing test")
        values = np.stack([np.mean(list(a.values()), axis=0) for a in est.values()])
        row = ss.average_once(values)
        summary.append(
            dict(
                variant=variant,
                study=study,
                method=label,
                updates=steps,
                metric=metric,
                **ss.interval(row),
            )
        )
        if steps in (0, STEPS[-1]):
            final[variant, study, label, metric] = values
    passed = {}
    decisions = []
    for variant, study in ((OLD, HELD), (NEW, HELD), (NEW, OTHER)):
        for label, baseline in [
            (MATCH, MEAS),
            (AGE, MEAS),
            (MATCH, AGE),
            (BAL, NET),
            *((BAL, k) for k in COMPS),
        ]:
            ok = True
            for metric in ss.ERRORS:
                gap = (
                    final[variant, study, baseline, metric]
                    - final[variant, study, label, metric]
                )
                estimate = ss.interval(ss.average_once(gap))
                wins = int((gap[:, 0] > 0).sum())
                ok &= estimate["value"] > 0 and (study != OTHER or estimate["lo"] > 0)
                entry = {
                    "variant": variant,
                    "study": study,
                    "method": label,
                    "reference": baseline,
                    "metric": metric,
                    "folds_better": wins,
                    **estimate,
                }
                changes.append(entry)
                if study == HELD and label == BAL and baseline in COMPS:
                    ok &= wins >= 2
            passed[variant, study, label, baseline] = ok
    for label, baseline in ((MATCH, MEAS), (BAL, NET)):
        decisions.append(
            {
                "question": label,
                "reference": baseline,
                "held": passed[NEW, HELD, label, baseline],
                "external": passed[NEW, OTHER, label, baseline],
            }
        )
    ci = ss.interval(ss.average_once(final[NEW, OTHER, BAL, "contrast_cosine"]))
    decisions.append(
        {
            "question": BAL,
            "reference": "all measured and pooled",
            "held": all(passed[NEW, HELD, BAL, s] for s in COMPS),
            "external": all(passed[NEW, OTHER, BAL, s] for s in COMPS) and ci["lo"] > 0,
        }
    )
    frame = pd.DataFrame(decisions)
    frame["passes"] = frame.held & frame.external
    print(frame.to_string(index=False), flush=True)
    return {
        "older_summary": pd.DataFrame(summary),
        "older_reductions": pd.DataFrame(changes),
        "older_decisions": frame,
    }


def older(variants, external, meta):
    tests = defaultdict(lambda: defaultdict(dict))
    ordering = []
    directions = []
    results = []
    group = meta[meta[af.OLDER]]
    if not group.index.is_unique or not meta.index.equals(external.index):
        raise ValueError("Seattle order changed")
    w = balanced_draws(group, ss.SEED)
    np.testing.assert_allclose(w, ss.weights(group, af.OLDER), rtol=0, atol=0)
    ordering.extend(weights_report(group, "all", OTHER))
    for variant, spaces in variants.items():
        for index, (sp, mean, m) in enumerate(spaces):
            q = subset(m, sp.test)
            if variant == NEW:
                ordering.extend(
                    weights_report(subset(m, sp.train), sp.name, "training")
                )
                ordering.extend(weights_report(q, sp.name, "held"))
            # Independent between held folds, identical for all measurements.
            obs = [
                (
                    HELD,
                    sp.coord[q.index].astype(float),
                    balanced_draws(q, ss.SEED + 1 + index),
                )
            ]
            if variant == NEW:
                x, n = ss.project(external.loc[group.index], sp.genes, mean, sp.dual)
                if n:
                    raise ValueError("Missing group")
                obs.append((OTHER, x, w))
            refs = references(sp, m)
            base = prior.gap(refs[MEAS])
            for k in (AGE, MATCH):
                delta = prior.gap(refs[k])
                directions.append(
                    {
                        "variant": variant,
                        "fold": sp.name,
                        "method": k,
                        "all_size": np.linalg.norm(base),
                        "size": np.linalg.norm(delta),
                        "distance": np.linalg.norm(base - delta),
                        "cosine": norm(base) @ norm(delta),
                    }
                )
            series = [(label, 0, 0, pred) for label, pred in refs.items()]
            series.extend(older_networks(variant, sp, m))
            for study, x, weights in obs:
                for label, seed, updates, pred in series:
                    metrics = ss.metrics(x, weights, pred)
                    for k, v in metrics.items():
                        samples = tests[variant, study, label, updates, k][sp.name]
                        if seed in samples:
                            raise ValueError("Duplicate")
                        samples[seed] = v
                    results.append(
                        dict(
                            variant=variant,
                            study=study,
                            fold=sp.name,
                            method=label,
                            seed=seed,
                            updates=updates,
                            **{k: v[0] for k, v in metrics.items()},
                        )
                    )
    return {
        "older_groups": pd.DataFrame(ordering),
        "older_training": pd.DataFrame(directions),
        "older_scores": pd.DataFrame(results),
        **summarize_age(tests),
    }


def score(source, folder, cache, earlier):
    complete = sf.lock()
    if set(complete) != set(sf.ARMS):
        raise ValueError("Incomplete comparison. Report failures before proceeding.")
    # The original shared panels failed before outcomes, and stay failed.
    sd.save(
        sd.ROOT / "absent.csv",
        serialized(sd.previous(earlier, *sd.mapping(source, folder)[:2])),
        True,
    )
    new = [sd.verify(cache, name) for name in sf.FOLDS]
    meta = af.metadata(source)
    old = [(space, mean, meta) for space, mean in ss.matrices(source, earlier)]
    for _, _, m in new:
        pd.testing.assert_frame_equal(m, meta, check_exact=True)
    for (a, _, _), (b, _, _) in zip(new, old, strict=True):
        for key in ("donor", "labels", "train", "test"):
            np.testing.assert_array_equal(getattr(a, key), getattr(b, key))
    target, donors = sd.target(source, folder)
    return {
        **ordinary(new, target, donors, complete),
        **older({OLD: old, NEW: new}, target, donors),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("psychad", "seattle", "private", "earlier"):
        p.add_argument(key, type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    for label, t in score(a.psychad, a.seattle, a.private, a.earlier).items():
        sd.save(sd.ROOT / f"{label}.csv", serialized(t), a.check)
