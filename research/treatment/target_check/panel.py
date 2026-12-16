"""Prepare the fixed 16 inputs and keep all drug-dependent estimates inside the split."""

import argparse
import hashlib
from collections import defaultdict

import numpy as np
import pandas as pd

from common import HERE, STUDY, VIEWS, dump, groups, read, sha

NEW = ["Protein measured", "Protein generated", "Same action", "Known genes"]
SLOTS = VIEWS + NEW
GEN = [6, 9, 11, 13]
MEAS = [5, 8, 10, 12]
SEEDS = [22, 251]
FRACS = [25, 50, 75, 100]
MEAN = "Training mean"
BASE = "Ridge original"
FULL = "Ridge all"
MIS = "Ridge coverage"
PURE = "Ridge measured"
NEAR = "Same action"
PRIMARY = "Target ParticleGAN"
SUB = "Target measured"
OMIT = "Target omitted"
FRESH = "Earlier ParticleGAN"
REPEAT = {22: "", 251: " repeat"}


def add(part, signals, links):
    z = part.merge(
        signals[["key", "proxy", "generated", "covered", "local", "genes"]],
        on="key",
        how="left",
        validate="1:1",
    )
    z["Protein measured"] = z.proxy
    z["Protein generated"] = z.generated
    z["Known genes"] = z.covered.fillna(0)
    z["sets"] = ["|".join(links.get(key, [])) for key in z.key]
    z["count"] = z.genes.fillna(0).astype(int)
    if any(len(parse(r.sets)) != r.count for r in z.itertuples()):
        raise ValueError("missing target")
    return z.drop(columns=["proxy", "generated", "covered", "genes"])


def parse(x):
    return set(x.split("|")) if isinstance(x, str) and x else set()


def join():
    a, b = groups()
    prev = read("../growth_transfer/families.csv")
    if set(prev.old_family[prev.key.isin(a.key)]) & set(
        prev.old_family[prev.key.isin(b.key)]
    ):
        raise ValueError("previous families")
    sig = read("by_drug.csv")
    d = read("link_scores.csv")
    links = defaultdict(list)
    for r in d.itertuples():
        links[r.key].append(f"{r.gene}:{r.sign:+d}")
    t = add(a, sig, links)
    x = add(b, sig, links)
    before = set().union(*(parse(v) for v in t.sets))
    genes = {v.split(":")[0] for v in before}
    x["seen_action"] = [bool(before & parse(v)) for v in x.sets]
    x["unseen"] = [
        bool(parse(v)) and not bool(genes & {g.split(":")[0] for g in parse(v)})
        for v in x.sets
    ]
    if (
        t.family.isna().any()
        or x.family.isna().any()
        or "direct" in x
        or set(t.key) & set(x.key)
    ):
        raise ValueError("outcome leak")
    return t, x


def permute(t, rng):
    # Move the complete target annotation. Preserve drug, chemistry, previous scores and outcome.
    columns = ["sets", NEW[0], NEW[1], NEW[3], "count", "local"]
    z = t.copy()
    counts = t["count"].clip(upper=3).to_numpy()
    for j in (1, 2, 3):
        idx = np.flatnonzero(counts == j)
        cand = rng.permutation(idx)
        for k in columns:
            z.iloc[idx, z.columns.get_loc(k)] = t.iloc[cand][k].to_numpy()
    return z


def shared(a, z):
    # Same gene and same direction. Median of matched scores per family then mean across families.
    look = defaultdict(set)
    for i, v in enumerate(a.sets):
        for g in parse(v):
            look[g].add(i)
    y = a.direct.to_numpy()
    families = a.family.to_numpy()
    fold = a.fold.to_numpy()
    out = []
    for r in z.itertuples():
        neighbors = set()
        for g in parse(r.sets):
            neighbors.update(look[g])
        byfamily = defaultdict(list)
        for j in sorted(neighbors):
            if families[j] != r.family and fold[j] != getattr(r, "fold", -1):
                byfamily[families[j]].append(y[j])
        out.append(
            (
                np.mean([np.median(v) for v in byfamily.values()])
                if byfamily
                else np.nan,
                len(byfamily),
            )
        )
    return np.asarray(out, dtype=float)


def data(a, z):
    if set(a.family) & set(z.family):
        raise ValueError("family split")
    train = a.reset_index(drop=True).copy()
    test = z.reset_index(drop=True).copy()
    for w in (train, test):
        f = shared(train, w)
        w[NEAR] = f[:, 0]
        w["neighbors"] = f[:, 1].astype(int)
    return train, test


def transform(x, z):
    if not np.isfinite(x[:, :12]).all() or np.isinf(z).any():
        raise ValueError("expected missing only in proxy features")
    means = np.array([np.nanmean(c) if np.isfinite(c).any() else 0.0 for c in x.T])
    scales = np.where(np.isnan(x), means, x).std(axis=0)
    result = np.tanh(
        (np.where(np.isnan(z), means, z) - means)
        / np.where(scales > 1e-12, scales, 1.0)
    )
    # Do not turn an unseen feature into a usable coordinate.
    result[:, scales <= 1e-12] = 0
    return result


def swapped(x):
    alt = x.copy()
    alt[:, GEN] = alt[:, MEAS]
    return alt


def omitted(x):
    alt = x.copy()
    alt[:, 12:] = 0
    return alt


def transformed(a, b):
    first, last = data(a, b)
    left = first[SLOTS].to_numpy(float)
    right = last[SLOTS].to_numpy(float)
    return first, last, transform(left, left), transform(left, right)


def at_fraction(tr, pct):
    fams = sorted(
        set(tr.family),
        key=lambda f: hashlib.sha256(("targets.20261216:" + f).encode()).hexdigest(),
    )
    return tr[tr.family.isin(fams[: int(np.ceil(len(fams) * pct / 100))])].copy()


def get_inputs():
    a = read("train.csv")
    b = read("inputs.csv")
    if (
        set(a.family) & set(b.family)
        or "direct" in b
        or "fold" in b
        or "target" in b
        or not b.key.is_unique
    ):
        raise ValueError("invalid input files")
    return a, b


def run(check):
    a, b = join()
    dump("train.csv", a, check)
    dump("inputs.csv", b, check)
    t, x = data(a, b)
    dump(
        "neighbors.csv",
        pd.concat(
            [
                z[["key", "name", "family", NEAR, "neighbors"]].assign(group=k)
                for k, z in [("development", t), ("held", x)]
            ],
            ignore_index=True,
        ),
        check,
    )
    counts = {
        "study": STUDY,
        "plan": sha(HERE / "PLAN.md"),
        "rules": sha(HERE / "MODELS.md"),
        "features": SLOTS,
    }
    for k, z in [("training", t), ("test", x)]:
        counts[k] = {
            "drugs": len(z),
            "families": z.family.nunique(),
            "linked": int(z["count"].gt(0).sum()),
            "gene": int(z[NEW[0]].notna().sum()),
            "matched": int(z.local.notna().sum()),
            "seen": int(z[NEAR].notna().sum()),
        }
    counts["test"]["unseen"] = int(b.unseen.sum())
    if not x.seen_action.eq(x[NEAR].notna()).all():
        raise ValueError("shared action")
    dump("roster.json", counts, check)
    print(STUDY, counts["training"], counts["test"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
