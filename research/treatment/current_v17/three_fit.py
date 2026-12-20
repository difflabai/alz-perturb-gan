"""Freeze predictions before scoring. No function choosing weights receives target query responses."""

import argparse
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

import three_read as r
import three_search as search
from three_base import HERE, STUDY, D, L, P, save, stamp, table
from three_read import (
    ASSAY,
    AUX,
    CELLS,
    FEATURES,
    FLAG,
    LIMIT,
    META,
    OTHER,
    RISK,
)
from three_search import ARMS, PER, PG, SEARCH, first, m

ROUND = HERE.parents[1] / "rounds/2026-12-20-three"
TITLE = {
    "alz": "Alzheimer’s · low energy in neurons",
    "osteo": "Osteoporosis · low activity in bone cells",
    "copd": "COPD · low growth in airway cells",
}[D]
FULL = "Full regression"
SINGLE = "Strongest individual"
AVAIL = "Availability only"
RIDGE = "Full ridge"
REDUCED = "Regression without other assays"
MEAN = "Mean vote"
FRAC = (0.25, 0.5, 1.0)


@dataclass
class Design:
    family: np.ndarray
    group: np.ndarray
    order: np.ndarray
    other: np.ndarray
    counts: np.ndarray
    observed: np.ndarray
    kernels: dict

    def split(self, k, f):
        tr, te = m.Study.split(self, k, f)
        if not set(self.family[tr]).isdisjoint(self.family[te]) or set(
            self.group[tr]
        ) != set(range(4)) - {k}:
            raise ValueError("Bad outer split")
        return tr, te

    def predict(self, tr, te, level, target):
        if (
            len(tr) != len(level)
            or len(tr) != len(target)
            or not set(self.family[tr]).isdisjoint(self.family[te])
        ):
            raise ValueError("Crossed family")
        if not np.array_equal(level > LIMIT[STUDY], target):
            raise ValueError("Wrong label")
        levelrank = first.pct(level)
        v = self.other[te]
        pct = m.midrank(self.other[tr], v)
        reg = first.logistic(self.other[tr], target, v)
        nearest = m.neighbors(self.kernels["chemical"][np.ix_(te, tr)]) @ levelrank

        def ridge(k):
            return m.ridge(self.kernels[k], tr, levelrank, te)

        raw = np.column_stack(
            [
                v,
                pct.mean(1),
                reg,
                nearest,
                *[ridge(k) for k in ["chemical", "image", "rna"]],
                self.counts[te],
                *[ridge(k) for k in CELLS[:-1]],
            ]
        )
        diag = np.column_stack(
            [v > [LIMIT[j] for j in OTHER], pct.max(1), ridge("bone5")]
        )
        if (
            not np.isfinite(raw[:, [0, 1, 2, 3, 4, 5, 10, 11, 12, 13, 14, 15]]).all()
            or raw.shape != (len(te), 16)
            or not np.isfinite(diag).all()
        ):
            raise ValueError("Missing prediction")
        return raw, diag

    def design(self, tr, te, level, target):
        g = self.group[tr]
        x = np.full((len(tr), 16), np.nan)
        for k in np.unique(g):
            q = g == k
            x[q], _ = self.predict(tr[~q], tr[q], level[~q], target[~q])
        z, aux = self.predict(tr, te, level, target)
        return m.midrank(x, x), m.midrank(x, z), z, aux


def prepare(t, data, lab, obs, cells):
    mat = {**lab, **cells}
    n = len(t)
    if set(mat) != {"chemical", "rna", "image", *CELLS} or any(
        not np.isfinite(a).all() or a.shape != (n, n) for a in mat.values()
    ):
        raise ValueError("Misaligned matrices")
    if not np.array_equal(data.key, t.key) or not t.key.is_monotonic_increasing:
        raise ValueError("Mismatched input order")
    return Design(
        t.family.to_numpy(),
        t.fold.to_numpy(),
        t.order.to_numpy(),
        data[[RISK[k] for k in OTHER]].to_numpy(float),
        -data[["low", "high"]].to_numpy(float),
        obs,
        mat,
    )


def shuffle(g, k, level, target):
    rng = np.random.default_rng(20261220 + k)
    ix = np.arange(len(g))
    for a in np.unique(g):
        ix[g == a] = rng.permutation(ix[g == a])
    return level[ix], target[ix]


def slug(arm, k, f):
    return f"{k}-{int(f * 100)}-" + arm.replace(" ", "-")


def method(arm, rule=PG):
    return rule if arm == "All" else arm + " / " + rule


def static(study, tr, te, x, z, raw, aux, target):
    g = study.group[tr]
    ab = m.pairs(g, study.family[tr], target)
    j = int(search.quality(x, g, ab, target, False).argmax())
    q = pd.DataFrame(z, columns=FEATURES)
    q[ASSAY] = raw[:, :4]
    q[AUX] = aux
    q[MEAN] = z.mean(1)
    q[FULL] = first.logistic(x, target, z)
    q[REDUCED] = first.logistic(x[:, 4:], target, z[:, 4:])
    q[AVAIL] = first.logistic(study.observed[tr], target, study.observed[te])
    q[RIDGE] = m.linear(x, target.astype(float), z)
    q[SINGLE] = z[:, j]
    return q, j


def one(t, study, k, f, level, target, refit, check):
    tr, te = study.split(k, f)
    x, z, raw, aux = study.design(tr, te, level, target)
    a, j = static(study, tr, te, x, z, raw, aux, target)
    u = t.iloc[te]
    q = (
        u[["key", "fold"]]
        .assign(id=first.identifier(u), fraction=f)[META]
        .reset_index(drop=True)
    )
    q = pd.concat([q, a], axis=1)
    details = pd.concat([q[META], pd.DataFrame(raw, columns=FEATURES)], axis=1)
    rows = {}
    weights = []
    status = []
    for arm in ARMS if f == 1 else ["All"]:
        if arm == "Shuffled":
            v, y = shuffle(study.group[tr], k, level, target)
            xx, zz, _, _ = study.design(tr, te, v, y)
        else:
            xx, zz, y = x, z, target
        name = slug(arm, k, f)
        meta = {
            "code": stamp(HERE / "three_fit.py"),
            "search": stamp(HERE / "three_search.py"),
            "fold": k,
            "fraction": f,
            "panel": stamp(P / "panel.json"),
        }
        proposals, log = search.search(
            xx,
            zz,
            study.group[tr],
            study.family[tr],
            y,
            arm,
            meta,
            P / "runs" / (name + ".json.gz"),
            refit,
            check,
        )
        status.append(
            log.assign(
                fold=k,
                fraction=f,
                arm=arm,
                run=name,
                train=len(tr),
                held=len(te),
                strongest=FEATURES[j] if arm == "All" else "",
            )
        )
        for label in SEARCH:
            code = method(arm, label)
            b = proposals[label]
            rows[code] = zz @ b
            weights.append(
                dict(
                    rule=code,
                    fold=k,
                    fraction=f,
                    run=name,
                    **dict(zip(FEATURES, b, strict=True)),
                )
            )
        print(D, name, len(tr), len(te), flush=True)
    return (
        pd.concat([q, pd.DataFrame(rows)], axis=1),
        details,
        pd.concat(status, ignore_index=True),
        pd.DataFrame(weights),
    )


def rules(t):
    return [c for c in t if c not in META and not t[c].isna().all()]


def select(scores, t):
    choices = []
    ids = {}
    for f in FRAC:
        q = scores[scores.fraction == f]
        labels = rules(q)
        if (
            not np.array_equal(q.key, t.key)
            or not np.array_equal(q.id, first.identifier(t))
            or not np.array_equal(q.fold, t.fold)
        ):
            raise ValueError("Changed key")
        if not np.isfinite(q[labels].to_numpy()).all():
            raise ValueError("Missing score")
        for k in labels:
            codes = []
            for g in range(4):
                u = q[q.fold == g]
                h = u.sort_values([k, "key"], ascending=[False, True]).head(PER)
                if len(h) != PER:
                    raise ValueError("Not enough candidates")
                edge = h[k].iloc[-1]
                codes += h.id.tolist()
                choices.append(
                    h[META].assign(
                        rule=k,
                        position=np.arange(1, PER + 1),
                        score=h[k],
                        tied=u[k].eq(edge).sum(),
                        available=h[k].eq(edge).sum(),
                    )
                )
            if f == 1:
                ids[k] = codes
    return pd.concat(choices, ignore_index=True), ids


def receipt():
    files = [
        HERE / k
        for k in (
            "three_fit.py",
            "three_read.py",
            "three_search.py",
            "first_fit.py",
            "controller_fit.py",
            "warning_model.py",
        )
    ]
    files.extend(
        [
            L / "current_v17/mixture_rules.py",
            L / "measurement_plan/proposal_model.py",
            L / "repurpose/release.py",
            ROUND / "round.json",
            ROUND / "picks.json",
        ]
    )
    files.extend(
        [
            P / n
            for n in (
                "weights.csv",
                "scores.csv.gz",
                "raw.csv.gz",
                "training.csv",
                "choices.csv.gz",
                "panel.json",
                "prefix.json",
            )
        ]
    )
    runs = {p.name: stamp(p) for p in sorted((P / "runs").glob("*.json.gz"))}
    if set(runs) != {
        slug(a, k, f) + ".json.gz"
        for k in range(4)
        for f in FRAC
        for a in (ARMS if f == 1 else ["All"])
    }:
        raise ValueError("Wrong run set")
    return {
        "files": {p.name: stamp(p) for p in files},
        "runs": runs,
        "context": {
            k: stamp(folder / "three/cell/receipt.json")
            for k, folder in r.REPOS.items()
        },
    }


def frozen():
    t, data, _, _ = r.locked()
    if json.loads((P / "lock.json").read_text()) != receipt():
        raise ValueError("Predictions changed")
    z = table("scores.csv.gz")
    q, b = select(z, t)
    save("choices.csv.gz", q, True)
    save(ROUND / "picks.json", b, True)
    return t, data, z, q


def run(only, refit, check):
    t, data, lab, obs = r.locked()
    cells, prefix = r.cell(t)
    study = prepare(t, data, lab, obs, cells)
    rows = []
    for k in only if only else range(4):
        for f in FRAC:
            tr, _ = study.split(k, f)
            level = data[RISK[STUDY]].to_numpy(float)[tr]
            target = data[FLAG[STUDY]].to_numpy(bool)[tr]
            rows.append(one(t, study, k, f, level, target, refit, check))
    if only:
        return
    z, details, stat, weights = [
        pd.concat(q, ignore_index=True) for q in zip(*rows, strict=True)
    ]
    z = z.sort_values(["fraction", "key"], ignore_index=True)
    q, b = select(z, t)
    info = {
        "title": TITLE + " · three cell screens",
        "design": "Four chemical family groups. Five picks per group. Other tissues supplied where stated.",
        "source": "research/treatment/current_v17/THREE_FIT_PLAN.md",
        "endpoint": TITLE
        + ". One hit means a laboratory warning that needs a tissue check.",
    }
    for fn, val in [
        ("prefix.json", prefix),
        ("scores.csv.gz", z),
        ("raw.csv.gz", details),
        ("choices.csv.gz", q),
        ("weights.csv", weights),
        ("training.csv", stat),
        (ROUND / "round.json", info),
        (ROUND / "picks.json", b),
    ]:
        save(fn, val, check)
    save("lock.json", receipt(), check)
    frozen()
    print(D, len(b), "complete rankings", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, nargs="+", choices=range(4))
    p.add_argument("--refit", action="store_true")
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
