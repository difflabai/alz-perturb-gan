"""Hold families out, learn from a full reading or a warning, and let the incumbent stay."""

import argparse
import gzip
import hashlib
import json

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import warning_fit as fit
from warning_fit import m, pg, s

ROOT = s.HERE / "controllers"
FITS = ROOT / "fits"
ROUND = s.ROOT.parent / "rounds/2026-12-20-controllers"
BINARY = "Warning"
LEVEL = "Reading"
TOY = "Constructed"
ARMS = (BINARY, LEVEL, TOY)
PG = m.MAIN
RANDOM = "Random search"
LOCAL = "Local search"
INC = "Original best"
MEAN = "Example mean"
AVERAGE = "Input mean"
REVERSE = "Negative mean"
CENTRE = "Proposal mean"
REG = "Ridge"
SIMPLE = {"copd": "Image change", "osteo": REVERSE, "alz": "Count at 3.33"}[s.D]
STRATEGIES = (PG, RANDOM, LOCAL)
N = m.N * s.SPLITS
TRUTH = np.tile([1.0, -1.0], 8) / 4


def name(arm, method, keep=False, seed=None):
    tag = (
        method
        + (" with retention" if keep else "")
        + (f" {seed}" if seed is not None else "")
    )
    return arm + " / " + tag


MAIN = name(LEVEL, PG, True)
OLD = name(BINARY, PG)
NEW = name(LEVEL, PG)
EARLIER = name(BINARY, PG, True)


def pct(x):
    y = np.asarray(x, float)
    if y.ndim != 1 or not len(y) or not np.isfinite(y).all():
        raise ValueError("Missing training measurement")
    return (rankdata(y) - 0.5) / len(y)


def observed(keys):
    table = (
        s.table(s.WIDE / "outcomes.csv")
        .set_index("key", verify_integrity=True)
        .loc[list(keys)]
    )
    cols = {
        "copd": ["donor1", "donor2a"],
        "osteo": ["mts0", "mts14"],
        "alz": ["worst_viability"],
    }[s.D]
    x = table[cols].to_numpy(float)
    if not np.isfinite(x).all():
        raise ValueError("Missing raw result")
    y = -x.min(axis=1)
    flag = fit.labels(keys)
    np.testing.assert_array_equal(
        y > {"copd": 1.96, "osteo": -0.7, "alz": 1.0}[s.D], flag
    )
    return y, flag


def data(study, tr, y, te):
    # The withheld donors' or compounds' observations must not enter the percentile transform.
    if len(y) != len(tr) or set(study.family[tr]) & set(study.family[te]):
        raise ValueError("Training overlap")
    inside = np.empty((len(tr), 16))
    groups = study.group[tr]
    for group in np.unique(groups):
        k = groups == group
        inside[k] = study.raw(tr[~k], pct(y[~k]), tr[k])
    outside = study.raw(tr, pct(y), te)
    return m.midrank(inside, inside), m.midrank(inside, outside)


def ordered(group, family, y):
    left = []
    right = []
    for k in np.unique(group):
        ix = np.flatnonzero(group == k)
        i, j = np.where((y[ix, None] > y[ix]) & (family[ix, None] != family[ix]))
        left.append(ix[i])
        right.append(ix[j])
    return np.concatenate(left), np.concatenate(right)


def banks(seed, examples, record):
    gen = np.random.default_rng(seed)
    rand = gen.uniform(-1, 1, (24, 16))
    local = (
        examples[gen.integers(0, len(examples), 24)] + gen.normal(0, 0.1, (24, 16))
    ).clip(-1, 1)
    pgdraw = np.clip(np.asarray(record["steps"][-1]["raw"]), -1, 1)
    if (
        pgdraw.shape != rand.shape
        or pgdraw.shape != (24, 16)
        or not np.isfinite(pgdraw).all()
    ):
        raise ValueError("Invalid bank")
    return {PG: pgdraw, RANDOM: rand, LOCAL: local}


def choose(incumbent, score, candidate, quality):
    if not np.isfinite([score, quality]).all():
        raise ValueError("Invalid quality")
    return candidate if quality > score else incumbent


def file(arm, group, fraction):
    if arm == BINARY:
        return fit.slot(group, fraction)
    return FITS / f"{arm}-{group}-{int(100 * fraction)}.json.gz"


def train(arm, fold, f, tr, te, t, x, z, y, refit, check):
    group = t.fold.iloc[tr].to_numpy()
    family = t.family.iloc[tr].to_numpy()
    pairs = m.pairs(group, family, y) if arm == BINARY else ordered(group, family, y)
    if not pairs[0].size:
        raise ValueError("No usable training pairs")
    path = file(arm, fold, f)
    fresh = refit and (check or (arm != BINARY and not path.exists()))
    prev = None if fresh else json.loads(gzip.decompress(path.read_bytes()))
    prefs, log = m.search(x, pairs, pg.train if fresh else fit.replay(prev))
    log.update(
        fold=fold,
        fraction=f,
        training=t.key.iloc[tr].tolist(),
        test=t.key.iloc[te].tolist(),
    )
    if arm != BINARY:
        log.update(
            target=arm,
            features=hashlib.sha256(
                np.vstack([x, z]).astype("<f8").tobytes()
            ).hexdigest(),
            values=hashlib.sha256(y.astype("<f8").tobytes()).hexdigest(),
        )
    s.save(path, log, arm == BINARY or check or not fresh)
    if any(run["status"] != "completed" for run in log["runs"]):
        raise ValueError("Incomplete model, see " + path.name)
    return prefs, log, pairs


def compare(arm, x, z, y, prefs, log, ab):
    examples = np.random.default_rng(m.SEED).uniform(-1, 1, (64, 16))[log["selected"]]
    if len(examples) != 24 or len(log["runs"]) != 2:
        raise ValueError("Lost examples")
    base = float(log["original"][log["selected"][0]])
    if base != max(log["original"]):
        raise ValueError("Starting winner")
    inc = prefs[INC]
    np.testing.assert_array_equal(inc, m.unit(examples[0]))
    scores = {name(arm, k): z @ prefs[k] for k in (INC, MEAN, *STRATEGIES)}
    scores[name(arm, REG)] = m.linear(x, y if arm == BINARY else pct(y), z)
    scores[name(arm, AVERAGE)] = z.mean(1)
    scores[name(arm, REVERSE)] = -z.mean(1)
    if SIMPLE in m.FEATURES:
        scores[name(arm, SIMPLE)] = z[:, m.FEATURES.index(SIMPLE)]
    diag = []
    averaged = []
    retained = {k: [] for k in STRATEGIES}
    for j, seed in enumerate(m.SEEDS):
        rec = log["runs"][j]
        if (
            rec["seed"] != seed
            or rec["release"] != pg.RELEASE
            or rec["wheel"] != pg.WHEEL
            or rec["arm"] != m.ARM
        ):
            raise ValueError("Changed model receipt")
        samples = banks(seed, examples, rec)
        averaged.append(m.unit(samples[PG].mean(0)))
        for rule, w in samples.items():
            winner, i, q = m.preference(w, x, ab)
            if rec["choices"][rule] != {"index": i, "training": q}:
                raise ValueError("Unexpected choice")
            if rule == PG:
                np.testing.assert_array_equal(winner, prefs[m.SEPARATE[j]])
            selected = choose(inc, base, winner, q)
            retained[rule].append(selected)
            scores[name(arm, rule, False, seed)] = z @ winner
            scores[name(arm, rule, True, seed)] = z @ selected
            rank = np.argsort(-(z @ w.T), axis=0, kind="stable")[: m.N]
            distinct = len(np.unique(np.sort(rank, axis=0), axis=1).T)
            diag.append(
                {
                    "arm": arm,
                    "method": rule,
                    "seed": seed,
                    "n": len(x),
                    "pairs": len(ab[0]),
                    "incumbent": base,
                    "proposed": q,
                    "accepted": q > base,
                    "tied": q == base,
                    "index": i,
                    "distinct": distinct,
                }
            )
    for rule, w in retained.items():
        scores[name(arm, rule, True)] = z @ np.mean(w, axis=0)
    scores[name(arm, CENTRE)] = z @ np.mean(averaged, axis=0)
    if not np.isfinite(np.stack(list(scores.values()))).all():
        raise ValueError("Invalid score")
    return pd.DataFrame(scores), pd.DataFrame(diag)


def features(t, study, tr, te):
    val, warn = observed(t.key.iloc[tr])
    x, z = study.data(tr, warn, te)
    yield BINARY, x, z, warn
    u, v = data(study, tr, val, te)
    yield LEVEL, u, v, val
    yield TOY, x, z, x @ TRUTH


def one(t, study, old, k, f, refit, check):
    tr, te = study.split(k, f)
    zold = (
        old[(old.fold == k) & (old.fraction == f)]
        .set_index("key", verify_integrity=True)
        .loc[t.key.iloc[te]]
    )
    dfs = []
    stats = []
    for mode, x, z, y in features(t, study, tr, te):
        pref, log, ab = train(mode, k, f, tr, te, t, x, z, y, refit, check)
        pred, meta = compare(mode, x, z, y, pref, log, ab)
        if mode == BINARY:
            for method in [INC, MEAN, *STRATEGIES, REG, AVERAGE]:
                earlier = {REG: m.FITTED, AVERAGE: m.MEAN}.get(method, method)
                np.testing.assert_array_equal(pred[name(mode, method)], zold[earlier])
        if mode == TOY:
            pred["known"] = z @ TRUTH
        dfs.append(pred)
        stats.append(meta)
        print(s.D, k, f, mode, len(tr), len(ab[0]), flush=True)
    q = pd.concat(dfs, axis=1)
    if not q.columns.is_unique:
        raise ValueError("Duplicate label")
    return q.assign(fold=k, fraction=f, key=t.key.iloc[te].tolist()), pd.concat(
        stats, ignore_index=True
    ).assign(fold=k, fraction=f)


def rules(z, artificial=False):
    return [c for c in z.columns if " / " in c and c.startswith(TOY) == artificial]


def selections(z, t):
    labels = (t.name + " (" + t.key + ")").set_axis(t.key)
    out = []
    for f, a in z.groupby("fraction"):
        if list(a.key) != list(t.key) or not np.array_equal(a.fold, t.fold):
            raise ValueError("Wrong held set")
        for k in rules(a):
            x = (
                a.sort_values(["fold", k, "key"], ascending=[True, False, True])
                .groupby("fold")
                .head(m.N)
            )
            if len(x) != N or not x.key.is_unique:
                raise ValueError("Wrong budget")
            out.append(
                pd.DataFrame(
                    {
                        "fraction": f,
                        "rule": k,
                        "key": x.key,
                        "id": x.key.map(labels),
                        "fold": x.fold,
                        "rank": x.groupby("fold").cumcount() + 1,
                        "score": x[k],
                    }
                )
            )
    top = pd.concat(out, ignore_index=True)
    if top.isna().any().any() or set(top.fraction) != set(m.FRACTIONS):
        raise ValueError("Missing selections")
    picks = {n: q.id.tolist() for n, q in top[top.fraction.eq(1)].groupby("rule")}
    orig = json.loads((fit.ROUND / "picks.json").read_text())
    if picks[OLD] != orig[PG] or picks[name(BINARY, INC)] != orig[INC]:
        raise ValueError("Old ranking changed")
    return top, picks


def lock():
    files = [
        file(mode, k, f)
        for mode in [LEVEL, TOY]
        for k in range(s.SPLITS)
        for f in m.FRACTIONS
    ]
    if set(files) != set(FITS.glob("*.json.gz")):
        raise ValueError("Incomplete logs")
    files.extend(
        [
            s.OUT / "lock.json",
            s.HERE / "CONTROLLER_PLAN.md",
            s.HERE / "controller_fit.py",
            s.HERE / "warning_eval.py",
            ROUND / "picks.json",
            ROUND / "round.json",
        ]
    )
    files.extend(ROOT / f for f in ["scores.csv.gz", "choices.csv.gz", "training.csv"])
    return {str(f.relative_to(s.ROOT.parent)): s.stamp(f) for f in files}


def frozen():
    t, _ = fit.frozen()
    if lock() != json.loads((ROOT / "lock.json").read_text()):
        raise ValueError("Changed predictions")
    z = s.table(ROOT / "scores.csv.gz")
    top, picks = selections(z, t)
    pd.testing.assert_frame_equal(
        s.table(ROOT / "choices.csv.gz"), top, check_exact=True
    )
    if json.loads((ROUND / "picks.json").read_text()) != picks:
        raise ValueError("Changed choices")
    return t, z, top


def run(groups, refit, check):
    if pg.RELEASE != "0.19.0" or pg.SEEDS != m.SEEDS or pg.STEPS[-1] != 1200:
        raise ValueError("Wrong release")
    t, old = fit.frozen()
    study = fit.study(t)
    out = [
        one(t, study, old, k, f, refit, check)
        for f in m.FRACTIONS
        for k in groups or range(s.SPLITS)
    ]
    if groups:
        return
    scores, meta = zip(*out, strict=True)
    z = (
        pd.concat(scores, ignore_index=True)
        .sort_values(["fraction", "key"])
        .reset_index(drop=True)
    )
    top, picks = selections(z, t)
    info = {
        "title": fit.NAME + " · should we keep the first rule?",
        "endpoint": "A hit identifies "
        + fit.ENDPOINT
        + ". It is a laboratory warning.",
        "design": "Retrospective check of training choices. Five places per held group of chemical families, 20 in total.",
        "source": "research/treatment/current_v17/CONTROLLER_PLAN.md",
    }
    for path, tab in [
        (ROOT / "scores.csv.gz", z),
        (ROOT / "training.csv", pd.concat(meta, ignore_index=True)),
        (ROOT / "choices.csv.gz", top),
        (ROUND / "round.json", info),
        (ROUND / "picks.json", picks),
    ]:
        s.save(path, tab, check)
    s.save(ROOT / "lock.json", lock(), check)
    frozen()
    print(len(z) * len(picks), "real scores", len(picks), "lists", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--groups", nargs="+", type=int, choices=range(s.SPLITS))
    p.add_argument("--refit", action="store_true")
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.groups, a.refit, a.check)
