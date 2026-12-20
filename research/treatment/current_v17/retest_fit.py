"""Pick retests by training on whole series and chemical families. No test utility here."""

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import retest_predict as p
import retest_reads as reads
import retest_roster as r
from retest_roster import FOLDS, FRACTIONS, D, K, P, digest, read, save

sys.path.append(str(r.LUNG / "current_v17"))
import mixture_rules as mix
from mixture_rules import BASE, ELITE, FORCED, LOCAL, PG, RANDOM, SEEDS

ROUND = r.HERE.parents[1] / "rounds/2026-12-20-retest"
EQUAL = "Equal vote"
RIDGE = "Fitted mixture"
PRIMARY = "Five"
ARMS = {
    PRIMARY: [],
    "Ordering": [],
    "Average precision": [],
    "Without profiles": p.PROFILE,
    "Without generated": ["Generated"],
}
BANK = [BASE, ELITE, PG, *SEEDS, FORCED, RANDOM, LOCAL]
RULES = [*p.FEATURES, EQUAL, RIDGE, *BANK]
NAME = {"copd": "COPD", "osteo": "Osteoporosis", "alz": "Alzheimer’s"}[D]


def pair_indices(t, y):
    a, b = [], []
    fam = t.family.to_numpy()
    for k in sorted(t.fold.unique()):
        ii = t.fold.eq(k).to_numpy()
        i, j = np.where((fam[ii, None] != fam[None, ii]) & y[ii, None] & ~y[None, ii])
        a.extend(np.flatnonzero(ii)[i])
        b.extend(np.flatnonzero(ii)[j])
    return np.asarray(a, int), np.asarray(b, int)


class Objective:
    def __init__(self, t, y, arm):
        if (
            not t.key.is_monotonic_increasing
            or not t.key.is_unique
            or y.dtype != bool
            or arm not in ARMS
            or len(t) != len(y)
        ):
            raise ValueError("Invalid training panel")
        self.groups = [np.flatnonzero(t.fold.eq(k)) for k in sorted(t.fold.unique())]
        if min(map(len, self.groups)) < K:
            raise ValueError("Short training group")
        self.pairs = pair_indices(t, y)
        self.mode = arm
        self.y = y

    def __call__(self, a):
        if not np.isfinite(a).all() or len(a) != len(self.y):
            raise ValueError("Wrong inputs")
        left, right = self.pairs
        n = len(left)
        ranked = np.zeros(a.shape[1], int)
        for start in range(0, n, 50000):
            s = slice(start, start + 50000)
            ranked += (1 + np.sign(a[left[s]] - a[right[s]])).sum(axis=0).astype(int)
        auc = ranked / (2 * n) if n else np.full(len(ranked), 0.5)
        if self.mode == "Ordering":
            return auc
        if self.mode == "Average precision":
            out = []
            for i in self.groups:
                v = self.y[i][np.argsort(-a[i], axis=0, kind="stable")]
                out.append(
                    (
                        v * (np.cumsum(v, axis=0) / np.arange(1, len(v) + 1)[:, None])
                    ).sum(0)
                    / max(1, int(self.y[i].sum()))
                )
            return np.mean(out, axis=0)
        hits = np.zeros(a.shape[1], int)
        more = np.zeros(a.shape[1], int)
        for i in self.groups:
            v = self.y[i][np.argsort(-a[i], axis=0, kind="stable")[:20]]
            hits += v[:K].sum(0)
            more += v.sum(0)
        # Lexical order. A deeper list cannot overturn one additional top-five hit.
        return hits + (more + 0.5 * auc) / (20 * len(self.groups) + 1)


def train(t, x, y, z, arm, key, refit, check):
    path = P / "runs" / (key + ".json.gz")
    dropped = ARMS[arm]
    inputs = {
        "features": p.FEATURES,
        "groups": p.GROUPS,
        "arm": arm,
        "drop": dropped,
        "train": mix.digest(x),
        "hits": mix.digest(y),
        "keys": t.key.tolist(),
        "families": t.family.tolist(),
        "folds": t.fold.tolist(),
        "test": mix.digest(z),
    }
    value = Objective(t, y, arm)
    start, keep = mix.starts(p.FEATURES, p.GROUPS, dropped)
    q = value(x @ start.T)
    best = np.argsort(-q, kind="stable")[:24]
    w = start[best]
    baseline = q[best[0]]
    targets = 2 * w - 1
    fresh = refit and (check or not path.exists())
    old = None if fresh else json.loads(gzip.decompress(path.read_bytes()))
    if old is not None and old["inputs"] != inputs:
        raise ValueError("Changed features")
    audit = {"inputs": inputs, "scores": q.tolist(), "elite": best.tolist(), "runs": []}
    chosen = {BASE: w[0], ELITE: w.mean(0)}
    collect = {k: [] for k in [PG, RANDOM, LOCAL, FORCED]}
    stats = []
    pg = mix.fit.pg
    if pg.RELEASE != "0.19.0" or pg.SEEDS != (22, 251) or pg.STEPS[-1] != 1200:
        raise ValueError("Different release")
    for j, seed in enumerate(pg.SEEDS):
        rng = np.random.default_rng(seed)
        uniform = mix.fresh(rng, 24, keep)
        near = mix.project(
            w[rng.integers(0, 24, 24)] + rng.normal(0, 0.05, (24, 16)), keep
        )
        rec = pg.train(targets, seed, "v21-linear") if fresh else old["runs"][j]
        if (
            rec["seed"] != seed
            or rec["release"] != pg.RELEASE
            or rec["wheel"] != pg.WHEEL
            or rec["arm"] != "v21-linear"
            or rec["config"] != ["v21", "linear", 0.014]
        ):
            raise ValueError("Wrong proposal source")
        audit["runs"].append(rec)
        ok = rec["status"] == "completed" and rec["steps"][-1]["step"] == 1200
        if ok:
            raw = np.asarray(rec["steps"][-1]["raw"])
            if raw.shape != (24, 16):
                raise ValueError("Wrong search size")
            generated = mix.project((raw + 1) / 2, keep)
        else:
            generated = np.tile(w[0], (24, 1))
        for name, u in [(PG, generated), (RANDOM, uniform), (LOCAL, near)]:
            scores = value(x @ u.T)
            i = int(scores.argmax())
            accept = scores[i] > baseline
            a = u[i] if accept else w[0]
            collect[name].append(a)
            if name == PG:
                chosen[SEEDS[j]] = a
                collect[FORCED].append(u[i])
            top = np.argsort(-(z @ u.T), axis=0, kind="stable")[:K]
            count = np.unique(np.sort(top, axis=0), axis=1).shape[1]
            stats.append(
                {
                    "seed": seed,
                    "method": name,
                    "status": rec["status"] if name == PG else "completed",
                    "starter": p.FEATURES[best[0]] if best[0] < 16 else str(best[0]),
                    "initial": baseline,
                    "proposed": scores[i],
                    "accepted": bool(accept),
                    "distinct": count,
                    "active": int((u[i] > 1e-10).sum()),
                }
            )
    save(path, audit, check or not fresh)
    for method, a in collect.items():
        chosen[method] = np.mean(a, axis=0)
    params = np.stack([chosen[k] for k in BANK])
    if (
        params[:, ~keep].any()
        or (params < 0).any()
        or not np.allclose(params.sum(1), 1)
    ):
        raise ValueError("Invalid mixture")
    return params, pd.DataFrame(stats)


def cutoff():
    return float(read(r.OUT / "cutoffs.csv").set_index("method").cut.direct)


def identifier(t):
    return t.name.fillna("Unnamed") + " (" + t.key + ")"


def rules(z):
    return [k for k in z if k not in ["key", "id", "fold", "fraction"]]


def selections(z, t):
    labels = rules(z)
    picks = {}
    rows = []
    for f in FRACTIONS:
        sel = z[z.fraction.eq(f)]
        if (
            list(sel.key) != list(t.key)
            or not np.array_equal(sel.fold, t.fold)
            or not np.array_equal(sel.id, identifier(t))
        ):
            raise ValueError("Wrong predictions")
        for label in labels:
            if f < 1 and label not in RULES:
                if sel[label].notna().any():
                    raise ValueError("Unexpected score")
                continue
            if not np.isfinite(sel[label]).all():
                raise ValueError("Missing score")
            names = []
            for k in range(FOLDS):
                rank = (
                    sel[sel.fold.eq(k)]
                    .sort_values([label, "key"], ascending=[False, True])
                    .head(K)
                )
                if len(rank) != K:
                    raise ValueError("Short list")
                names += rank.id.tolist()
                rows.append(
                    rank[["key", "id", "fraction", "fold"]].assign(
                        rule=label, position=np.arange(1, K + 1), score=rank[label]
                    )
                )
            if f == 1:
                picks[label] = names
    return pd.concat(rows, ignore_index=True), picks


def one(panel, y, k, f, refit, check):
    tr, te, x, z = panel.features(y, k, f)
    t = panel.t
    ids = t[tr]
    target = y[tr] > panel.cut
    pred = t.loc[te, ["key", "fold"]].copy().assign(id=identifier(t[te]), fraction=f)
    pred[p.FEATURES] = z
    pred[EQUAL] = z.mean(1)
    pred[RIDGE] = p.line(x, z, target.astype(float))
    diag = []
    weights = []
    for arm in list(ARMS) if f == 1 else [PRIMARY]:
        key = f"{arm.replace(' ', '-')}-{int(f * 100)}-{k}"
        params, log = train(ids, x, target, z, arm, key, refit, check)
        labels = BANK if arm == PRIMARY else [arm + " / " + n for n in BANK]
        pred[labels] = z @ params.T
        diag.append(log.assign(fraction=f, fold=k, variant=arm))
        weights.append(
            pd.DataFrame(params, columns=p.FEATURES).assign(
                fraction=f, fold=k, rule=labels
            )
        )
        print(key, len(ids), len(z), flush=True)
    return (
        pred,
        pd.concat(diag, ignore_index=True),
        pd.concat(weights, ignore_index=True),
    )


def lock():
    paths = [
        P / "data.json",
        r.OUT / "cutoffs.csv",
        r.HERE / "retest_fit.py",
        r.HERE / "retest_predict.py",
        P / "scores.csv.gz",
        P / "choices.csv.gz",
        P / "training.csv",
        P / "weights.csv",
        ROUND / "round.json",
        ROUND / "picks.json",
    ]
    meta = {
        path.name: digest(path)
        for path in paths + [Path(mix.__file__), Path(mix.fit.pg.__file__)]
    }
    meta["runs"] = {
        path.name: digest(path) for path in sorted((P / "runs").glob("*.json.gz"))
    }
    if len(meta["runs"]) != FOLDS * (len(ARMS) + len(FRACTIONS) - 1):
        raise ValueError("Unexpected number of runs")
    return meta


def frozen():
    t, _ = r.locked()
    if json.loads((P / "lock.json").read_text()) != lock():
        raise ValueError("Changed predictions")
    z = read(P / "scores.csv.gz")
    top, picks = selections(z, t)
    save("choices.csv.gz", top, True)
    save(ROUND / "picks.json", picks, True)
    return t, z, top


def run(cache, fold, refit, check):
    t, _ = r.locked()
    first, resp, raw = reads.material(t, cache)
    chem, fam = r.chemistry(t)
    np.testing.assert_array_equal(fam, t.family)
    panel = p.predictors(t, first, raw, chem, cutoff())
    y = resp.direct.to_numpy()
    out = [
        one(panel, y, k, f, refit, check)
        for f in FRACTIONS
        for k in (fold if fold else range(FOLDS))
    ]
    if fold:
        return
    results, diag, params = zip(*out, strict=True)
    z = (
        pd.concat(results, ignore_index=True)
        .sort_values(["fraction", "key"])
        .reset_index(drop=True)
    )
    top, picks = selections(z, t)
    info = {
        "title": NAME + " · which first readings justify a retest?",
        "endpoint": "Above the fixed gene activity threshold on another plate. This does not establish a treatment effect.",
        "design": "Retrospective development study. Hold out entire series and chemical families. Five choices per group, 20 in total.",
        "source": "research/treatment/current_v17/RETEST_PLAN.md",
    }
    for path, result in [
        ("scores.csv.gz", z),
        ("choices.csv.gz", top),
        ("training.csv", pd.concat(diag, ignore_index=True)),
        ("weights.csv", pd.concat(params, ignore_index=True)),
        (ROUND / "round.json", info),
        (ROUND / "picks.json", picks),
    ]:
        save(path, result, check)
    save("lock.json", lock(), check)
    frozen()
    print(D, len(picks), "lists", len(z), "rows", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("cache", type=Path)
    a.add_argument("--fold", type=int, nargs="+", choices=range(FOLDS))
    a.add_argument("--refit", action="store_true")
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))
