"""Train within families reserved for learning. No evaluated family is available in a fit."""

import argparse
import json
from dataclasses import dataclass
from unittest.mock import patch

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import MACCSkeys, rdFingerprintGenerator
from sklearn.ensemble import RandomForestClassifier

import recheck_read as r
import three_fit as common
import three_read as earlier
import three_search as search
from recheck_read import AUX, CROSS, FEATURES, HEAD, KERNELS, OPEN, YES, P
from three_base import HERE, D, save, stamp, table
from three_search import SEARCH, first, m

ARMS = {
    "All": [],
    "Pairs": [],
    "Without other screens": CROSS,
    "Without networks": KERNELS[3:],
    "Without structures": KERNELS,
    "Without first": HEAD,
    "First only": FEATURES[5:],
    "Published tokenizer": [],
    "Shuffled": [],
}
GROUPS = [
    FEATURES,
    HEAD,
    KERNELS[:3],
    KERNELS[3:],
    CROSS,
    HEAD + KERNELS[:3],
    HEAD + KERNELS[3:],
    FEATURES[5:],
]
SCALED = ["Scaled " + k for k in FEATURES]
ADDED = ["Published ChemBERTa", *AUX]
META = ["key", "id", "fold", "fraction"]
FRAC = (0.25, 0.5, 1.0)
LOG = "Full logistic"
RIDGE = "Full ridge"
SMALL = "First logistic"
RF = "Forest"
BEST = "Training winner"
ROUND = HERE.parents[1] / "rounds/2026-12-20-recheck"
ENDPOINT = {
    "copd": "Active in both CFTR variant follow-ups",
    "osteo": "Active Shn3 response with both checks clear",
    "alz": "Thioflavin T inhibition and inactive optical control",
}[D]


def gram(t, a, q):
    mol = [Chem.MolFromSmiles(k) for k in t.smiles]
    fg = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False
    )

    def build(fn):
        v = list(map(fn, mol))
        return np.array([DataStructs.BulkTanimotoSimilarity(p, v) for p in v])

    kernels = {
        "morgan": build(fg.GetFingerprint),
        "maccs": build(MACCSkeys.GenMACCSKeys),
    }
    for label in ("atom", "tau", "published"):
        z = a[label].copy().astype(float)
        if label == "atom":
            z[q.missing.gt(0)] = np.nan
        if label == "tau":
            z[q.parent.isna()] = np.nan
        kernels[label] = earlier.cosine(z)
    for k, v in kernels.items():
        if (
            v.shape != (len(t), len(t))
            or not np.allclose(v.T, v)
            or not np.isfinite(v).all()
        ):
            raise ValueError("Similarity matrix " + k)
    return kernels


def assay(x, y, z):
    ok = np.isfinite(x)
    if ok.sum() < 2 or np.ptp(x[ok]) == 0:
        return np.full(len(z), np.nan)
    mu = x[ok].mean()
    sd = x[ok].std()
    return m.linear((x[ok, None] - mu) / sd, y[ok], (z[:, None] - mu) / sd)


@dataclass
class Design:
    group: np.ndarray
    family: np.ndarray
    order: np.ndarray
    raw: np.ndarray
    extra: np.ndarray
    aux: np.ndarray
    kernels: dict

    def split(self, k, f):
        tr, te = m.Study.split(self, k, f)
        if not set(self.family[tr]).isdisjoint(self.family[te]) or not np.all(
            self.group[te] == k
        ):
            raise ValueError("Group overlap")
        return tr, te

    def estimate(self, tr, te, y):
        if (
            len(y) != len(tr)
            or not np.isin(y, [0, 1]).all()
            or not set(self.family[tr]).isdisjoint(self.family[te])
        ):
            raise ValueError("Bad training split")
        if not len(tr):
            return np.column_stack(
                [self.raw[te], np.full((len(te), 11), np.nan)]
            ), np.full(len(te), np.nan)
        v = y.astype(float)

        def ridge(k):
            return m.ridge(self.kernels[k], tr, v, te)

        neighbors = m.neighbors(self.kernels["morgan"][np.ix_(te, tr)]) @ v
        other = [assay(c[tr], v, c[te]) for c in self.extra.T]
        z = np.column_stack(
            [
                self.raw[te],
                neighbors,
                ridge("morgan"),
                ridge("maccs"),
                ridge("atom"),
                ridge("tau"),
                *other,
            ]
        )
        return z, ridge("published")

    def design(self, tr, te, y):
        g = self.group[tr]
        x = np.full((len(tr), 16), np.nan)
        xp = np.full(len(tr), np.nan)
        for k in np.unique(g):
            keep = g == k
            x[keep], xp[keep] = self.estimate(tr[~keep], tr[keep], y[~keep])
        z, zp = self.estimate(tr, te, y)
        if (
            x.shape != (len(tr), 16)
            or z.shape != (len(te), 16)
            or np.isinf(x).any()
            or np.isinf(z).any()
        ):
            raise ValueError("Invalid training features")
        train = m.midrank(x, x)
        test = m.midrank(x, z)
        alt = FEATURES.index("ChemBERTa")
        u, v = train.copy(), test.copy()
        u[:, alt] = m.midrank(xp[:, None], xp[:, None])[:, 0]
        v[:, alt] = m.midrank(xp[:, None], zp[:, None])[:, 0]
        return train, test, u, v, z, zp


def prepare(t, a, q, x):
    if not t.key.equals(q.key) or not t.sid.equals(x.sid):
        raise ValueError("Different compounds")
    return Design(
        t.fold.to_numpy(),
        t.family.to_numpy(),
        t.order.to_numpy(),
        x[HEAD].to_numpy(float),
        x[CROSS].to_numpy(float),
        x[AUX].to_numpy(float),
        gram(t, a, q),
    )


def raw_order(z):
    if np.isinf(z).any():
        raise ValueError("Infinite score")
    # Only for ordering. The signed measured values and missing indicators live in raw.csv.gz.
    return np.where(np.isfinite(z), z, -1.0e12)


def baseline(study, tr, te, x, z, y, raw, token):
    label = FEATURES + ADDED
    original = np.column_stack([raw, token, study.aux[te]])
    data = pd.DataFrame(original, columns=label)
    rows = pd.DataFrame(raw_order(original), columns=label)
    rows[SCALED] = z
    rows["Equal vote"] = z.mean(1)
    if np.unique(y).size < 2:
        for name in [LOG, RIDGE, RF, SMALL, "First ridge", "Availability", BEST]:
            rows[name] = float(y[0]) if len(y) else 0.5
        return rows, data, "no variation"
    group = study.group[tr]
    ab = m.pairs(group, study.family[tr], y)
    j = int(search.quality(x, group, ab, y, False).argmax())
    rows[BEST] = z[:, j]
    rows[LOG] = first.logistic(x, y, z)
    rows[SMALL] = first.logistic(x[:, :5], y, z[:, :5])
    rows[RIDGE] = m.linear(x, y.astype(float), z)
    rows["First ridge"] = m.linear(x[:, :5], y.astype(float), z[:, :5])
    availability = np.isfinite(study.extra).astype(float)
    rows["Availability"] = first.logistic(availability[tr], y, availability[te])
    model = RandomForestClassifier(
        n_estimators=300,
        min_samples_leaf=5,
        max_features="sqrt",
        random_state=20261220,
        n_jobs=1,
    )
    model.fit(x, y.astype(int))
    rows[RF] = model.predict_proba(z)[:, 1]
    return rows, data, FEATURES[j]


def identifier(t):
    return "SID " + t.sid.astype(str) + " (" + t.key + ")"


def one(t, study, k, f, train_result, refit, check):
    whole, te = study.split(k, f)
    if (
        len(train_result) != len(whole)
        or not np.isin(train_result, [YES, r.NO, OPEN]).all()
    ):
        raise ValueError("Unexpected labels")
    known = train_result != OPEN
    tr = whole[known]
    y = train_result[known] == YES
    x, z, u, v, raw, token = study.design(tr, te, y)
    rows, data, strongest = baseline(study, tr, te, x, z, y, raw, token)
    desc = (
        t.iloc[te]
        .assign(id=identifier(t.iloc[te]), fraction=f)[META]
        .reset_index(drop=True)
    )
    g = study.group[tr]
    family = study.family[tr]
    status = []
    w = []
    proposed = {}
    for arm in ARMS if f == 1 else ["All"]:
        xx, zz, yn = x, z, y
        if arm == "Published tokenizer":
            xx, zz = u, v
        if arm == "Shuffled":
            rng = np.random.default_rng(20261220 + k)
            yn = y.copy()
            for j in np.unique(g):
                yn[g == j] = rng.permutation(yn[g == j])
            xx, zz, *_ = study.design(tr, te, yn)
        label = common.slug(arm, k, f)
        meta = {
            "code": stamp(HERE / "recheck_fit.py"),
            "search": stamp(HERE / "three_search.py"),
            "panel": stamp(P / "panel.json"),
            "name": label,
        }
        with patch.multiple(search, FEATURES=FEATURES, GROUPS=GROUPS, ARMS=ARMS):
            out, log = search.search(
                xx,
                zz,
                g,
                family,
                yn,
                arm,
                meta,
                P / "fits" / (label + ".json.gz"),
                refit,
                check,
            )
        status.append(
            log.assign(
                fold=k,
                fraction=f,
                arm=arm,
                train=len(tr),
                train_unknown=len(whole) - len(tr),
                held=len(te),
                train_families=len(set(family)),
                train_hits=yn.sum(),
                strongest=strongest if arm == "All" else "",
            )
        )
        for base in SEARCH:
            rule = common.method(arm, base)
            proposed[rule] = zz @ out[base]
            w.append(
                dict(
                    fold=k,
                    fraction=f,
                    rule=rule,
                    **dict(zip(FEATURES, out[base], strict=True)),
                )
            )
        print(D, label, "complete", flush=True)
    return (
        pd.concat([desc, rows, pd.DataFrame(proposed)], axis=1),
        pd.concat([desc, data], axis=1),
        pd.concat(status, ignore_index=True),
        pd.DataFrame(w),
    )


def rules(q):
    return [k for k in q if k not in META and not q[k].isna().all()]


def select(t, z):
    chosen = []
    ids = {}
    if len(z) != len(FRAC) * len(t):
        raise ValueError("Not a full prediction set")
    for f in FRAC:
        q = z[z.fraction == f]
        if (
            not np.array_equal(q.id, identifier(t))
            or not np.array_equal(q.key, t.key)
            or not np.array_equal(q.fold, t.fold)
            or not np.isfinite(q[rules(q)].to_numpy()).all()
        ):
            raise ValueError("Missing score")
        for name in rules(q):
            keys = []
            for k in range(4):
                group = q[q.fold == k]
                b = group.sort_values([name, "key"], ascending=[False, True]).head(5)
                cut = b[name].iloc[-1]
                if len(b) != 5:
                    raise ValueError("Five required")
                keys += b.id.tolist()
                chosen.append(
                    b[META].assign(
                        rule=name,
                        position=np.arange(1, 6),
                        score=b[name],
                        tied=group[name].eq(cut).sum(),
                        places=b[name].eq(cut).sum(),
                    )
                )
            if f == 1:
                ids[name] = keys
    return pd.concat(chosen, ignore_index=True), ids


def receipt():
    files = [
        HERE / name
        for name in [
            "recheck_fit.py",
            "three_search.py",
            "three_read.py",
            "three_fit.py",
            "warning_model.py",
            "mixture_rules.py",
            "first_fit.py",
            "RECHECK_FIT_PLAN.md",
        ]
    ]
    files.extend(
        [
            P / name
            for name in [
                "panel.json",
                "scores.csv.gz",
                "raw.csv.gz",
                "choices.csv.gz",
                "weights.csv",
                "training.csv",
            ]
        ]
    )
    files.extend([ROUND / "round.json", ROUND / "picks.json"])
    runs = {p.name: stamp(p) for p in sorted((P / "fits").glob("*.json.gz"))}
    if set(runs) != {
        common.slug(a, k, f) + ".json.gz"
        for k in range(4)
        for f in FRAC
        for a in (ARMS if f == 1 else ["All"])
    }:
        raise ValueError("Incomplete model fits")
    return {"files": {p.name: stamp(p) for p in files}, "runs": runs}


def frozen():
    t, _, q, x, y = r.frozen()
    if json.loads((P / "lock.json").read_text()) != receipt():
        raise ValueError("Changed scores")
    z = table(P / "scores.csv.gz")
    c, ids = select(t, z)
    save(P / "choices.csv.gz", c, True)
    save(ROUND / "picks.json", ids, True)
    return t, q, x, y, z, c


def run(only, refit, check):
    t, a, q, x, y = r.frozen()
    study = prepare(t, a, q, x)
    parts = []
    for k in only if only else range(4):
        for f in FRAC:
            tr, _ = study.split(k, f)
            parts.append(one(t, study, k, f, y.result.to_numpy()[tr], refit, check))
    if only:
        return
    z, raw, status, w = [
        pd.concat(v, ignore_index=True) for v in zip(*parts, strict=True)
    ]
    z = z.sort_values(["fraction", "key"], ignore_index=True)
    raw = raw.sort_values(["fraction", "key"], ignore_index=True)
    c, ids = select(t, z)
    meta = {
        "title": "Matched laboratory retests · " + ENDPOINT,
        "design": "Five per held group. Families are held out together.",
        "endpoint": ENDPOINT + ". Inconclusive stays unknown.",
        "source": "research/treatment/current_v17/RECHECK_FIT_PLAN.md",
    }
    for f, v in [
        ("scores.csv.gz", z),
        ("raw.csv.gz", raw),
        ("training.csv", status),
        ("choices.csv.gz", c),
        ("weights.csv", w),
        (ROUND / "round.json", meta),
        (ROUND / "picks.json", ids),
    ]:
        save(P / f, v, check)
    save(P / "lock.json", receipt(), check)
    frozen()
    print(D, len(ids), "locked", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--only", type=int, nargs="+", choices=range(4))
    p.add_argument("--refit", action="store_true")
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
