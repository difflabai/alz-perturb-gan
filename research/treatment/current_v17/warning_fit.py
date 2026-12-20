"""Fit each warning rule with the receiving chemical families held out."""

import argparse
import json
import sys
import numpy as np
import pandas as pd
import context_rank as cr
import warning_model as m
import warning_sources as s

sys.path.insert(0, str(s.LUNG / "measurement_plan"))
import proposal_model as pg

ROUND = s.ROOT.parent / "rounds/2026-12-20-cell-warnings"
NAME = {"copd": "COPD", "osteo": "Osteoporosis", "alz": "Alzheimer’s"}[s.D]
ENDPOINT = {
    "copd": "low airway growth in either donor",
    "osteo": "a low MTS metabolic reading at either time",
    "alz": "low ATP at either reading",
}[s.D]
FITS = s.OUT / "fits"


def study(t):
    v, c, _ = cr.inputs.study()
    registry = v[v.test]
    ix = registry.index.to_numpy()
    if list(registry.key) != list(t.key):
        raise ValueError("Changed chemistry axis")
    mat = {1: c[np.ix_(ix, ix)]}
    static = np.full((len(t), 16), np.nan)
    static[:, [2, 3]] = t[["length", "cosine"]].to_numpy(float)
    static[:, [6, 7]] = -t[["low", "high"]].to_numpy(float)
    img = s.table(s.IN / "jump.csv.gz").set_index("jump", verify_integrity=True)
    a = img.reindex(t.jump).to_numpy(float)
    np.testing.assert_allclose(
        np.linalg.norm(a, axis=1), t.length, equal_nan=True, rtol=1.0e-11
    )
    raw = s.read(s.WIDE / "vectors.csv.gz").query('pool=="near"').drop(columns="pool")
    b = raw.set_index("key", verify_integrity=True).reindex(t.key).to_numpy(float)
    if a.shape[1] != 737 or b.shape[1] != 978:
        raise ValueError("Missing image or RNA columns")
    for j, z, p in [(4, a, t.image), (5, b, t.rna)]:
        if (
            not np.array_equal(np.isfinite(z).all(axis=1), p)
            or not np.isnan(z[~p]).all()
        ):
            raise ValueError("Incomplete measurement")
        k = cr.roster.kernels.cosine(np.nan_to_num(z))
        if not np.array_equal(np.diag(k) > 0, p):
            raise ValueError("Invalid zero vector")
        mat[j] = k
    prompts, bits = cr.cf.frozen()
    rep = cr.drug_vectors(prompts, bits, v)
    r = cr.cd.BASE
    base = prompts[prompts.state.eq(r)]
    if list(base.key) != ["blank", *v.key]:
        raise ValueError("Reference ordering")
    h = cr.unpack(bits[base.index, 1]).astype(float)
    rep[r] = h[1:] - h[0]
    if list(cr.cd.CONTEXTS) != ["reference", "direct", "projected", "generated"]:
        raise ValueError("Changed CellGemma profiles")
    for i, key in enumerate(cr.cd.CONTEXTS):
        h = rep[key][ix]
        static[:, 8 + i * 2] = np.linalg.norm(h, axis=1)
        mat[9 + i * 2] = cr.roster.kernels.cosine(h)
    cov = np.column_stack([t.image, t.rna, t.low.notna(), t.high.notna()]).astype(float)
    result = m.Study(
        t.family.to_numpy(), t.fold.to_numpy(), t.order.to_numpy(), static, mat, cov
    )
    result.validate()
    return result


def labels(keys):
    """Materialize only this fit's training rows from the historical screen."""
    a = (
        s.table(s.WIDE / "outcomes.csv")
        .set_index("key", verify_integrity=True)
        .loc[list(keys)]
        .copy()
    )
    y = cr.evaluate.call(a, s.D).flag
    if not y.equals(a.flag) or list(y.index) != list(keys):
        raise ValueError("Mismatched training outcomes")
    return y.to_numpy(float)


def replay(log):
    def load(examples, seed, arm):
        idx = m.SEEDS.index(seed)
        rec = log["runs"][idx]
        if (
            rec["seed"] != seed
            or rec["arm"] != arm
            or rec["release"] != pg.RELEASE
            or rec["wheel"] != pg.WHEEL
        ):
            raise ValueError("Changed fit")
        expected = np.random.default_rng(m.SEED).uniform(-1, 1, (64, 16))[
            log["selected"]
        ]
        np.testing.assert_array_equal(expected, examples)
        return rec

    return load


def slot(fold, fraction):
    return FITS / f"group-{fold}-{int(fraction * 100)}.json.gz"


def open_fit(fold, fraction):
    import gzip

    return json.loads(gzip.decompress(slot(fold, fraction).read_bytes()))


def fit_one(t, study, fold, fraction, check, refit):
    train, test = study.split(fold, fraction)
    y = labels(t.key.iloc[train])
    fit = pg.train if refit else replay(open_fit(fold, fraction))
    scores, prefs, log = m.predict(study, train, y, test, fit)
    log.update(
        fold=fold,
        fraction=fraction,
        training=t.key.iloc[train].tolist(),
        test=t.key.iloc[test].tolist(),
    )
    s.save(slot(fold, fraction), log, check)
    # Save before returning. A failed run cannot be silently dropped from the comparison.
    if any(not np.isfinite(x).all() for x in scores.values()):
        raise RuntimeError(
            f"Incomplete run in group {fold} at {fraction}. See fit log. No substitution."
        )
    frame = pd.DataFrame(scores)
    frame.insert(0, "key", t.key.iloc[test].tolist())
    frame.insert(0, "fold", fold)
    frame.insert(0, "fraction", fraction)
    weights = pd.DataFrame.from_dict(prefs, orient="index", columns=m.FEATURES)
    weights = (
        weights.rename_axis("rule").reset_index().assign(fold=fold, fraction=fraction)
    )
    row = dict(
        fraction=fraction,
        fold=fold,
        train=len(train),
        families=t.family.iloc[train].nunique(),
        inner_pairs=log["pairs"],
        test=len(test),
        held=t.family.iloc[test].nunique(),
        statuses=" | ".join(v["status"] for v in log["runs"]),
    )
    print(s.D, fraction, fold, row["statuses"], flush=True)
    return frame, weights, row


def picks(q, t):
    ids = t.set_index("key")
    result = {}
    part = q[q.fraction.eq(1)]
    if (
        not part.key.is_unique
        or set(part.key) != set(t.key)
        or not np.isfinite(part[m.NAMES]).all().all()
    ):
        raise ValueError("Incomplete final scores")
    for name in m.NAMES:
        order = part.sort_values(["fold", name, "key"], ascending=[True, False, True])
        keys = order.groupby("fold").head(m.N).key
        if len(keys) != s.SPLITS * m.N:
            raise ValueError("Unequal budget")
        result[name] = [ids.at[k, "name"] + " (" + k + ")" for k in keys]
    return result


def record():
    return dict(
        title=NAME + " · which tests need a closer look?",
        endpoint="A pass here means we correctly flagged "
        + ENDPOINT
        + ". It is a laboratory warning.",
        design="Historical check. Five choices per held group of drug families. Finding a warning does not count as a treatment success.",
        source="research/treatment/current_v17/WARNING_PLAN.md",
    )


def lock():
    files = [
        s.OUT / f
        for f in ("inputs.json", "weights.csv", "predictions.csv.gz", "splits.csv")
    ]
    files += [s.HERE / f for f in ("warning_model.py", "warning_fit.py")]
    files += [s.WIDE / "outcomes.csv", ROUND / "picks.json", ROUND / "round.json"]
    files += [slot(k, a) for a in m.FRACTIONS for k in range(s.SPLITS)]
    return dict(
        study=s.D,
        proposal=s.stamp(s.LUNG / "measurement_plan/proposal_model.py"),
        release=s.stamp(s.LUNG / "repurpose/release.py"),
        files={str(f.relative_to(s.ROOT.parent)): s.stamp(f) for f in files},
    )


def frozen():
    t = s.frozen()
    if json.loads((s.OUT / "lock.json").read_text()) != lock():
        raise ValueError("Changed fits")
    z = s.table("predictions.csv.gz")
    if json.loads((ROUND / "picks.json").read_text()) != picks(z, t):
        raise ValueError("Changed selection")
    for a in m.FRACTIONS:
        q = z[z.fraction.eq(a)].sort_values("key")
        if list(q.key) != list(t.key) or list(q.fold) != list(t.fold):
            raise ValueError("Mismatched prediction rows")
    return t, z


def run(check, refit):
    if not check and not refit:
        raise ValueError("Replay requires --check")
    if pg.RELEASE != "0.19.0" or pg.SEEDS != m.SEEDS or pg.STEPS[-1] != 1200:
        raise ValueError("Wrong version")
    t = s.frozen()
    data = study(t)
    z, w, r = zip(
        *(
            fit_one(t, data, k, a, check, refit)
            for a in m.FRACTIONS
            for k in range(s.SPLITS)
        ),
        strict=True,
    )
    scores = pd.concat(z, ignore_index=True)
    s.save("predictions.csv.gz", scores, check)
    s.save("weights.csv", pd.concat(w, ignore_index=True), check)
    s.save("splits.csv", pd.DataFrame(r), check)
    s.save(ROUND / "round.json", record(), check)
    s.save(ROUND / "picks.json", picks(scores, t), check)
    s.save("lock.json", lock(), check)
    frozen()
    print(len(scores) * len(m.NAMES), "scores", len(m.NAMES), "rules")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--refit", action="store_true")
    args = parser.parse_args()
    run(args.check, args.refit)
