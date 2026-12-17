"""Evaluate measured repeats after checking the forecast and shortlist hashes."""

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from data import BASE, BIN, HERE, KEY, RIDGE, SEEDS, STUDY, UNIT, r, read, roster, write
from lock import FAVORITES, HIGH, OLDOUT, choices, first, inventory, panels

MAIN = "Common"
ALL = "Expanded"
SAME = "Any project"
OTHER = "Different projects"
SG = 17032026
N = 5000
PG = ["ParticleGAN 1200 / " + str(s) for s in SEEDS]


def load():
    lock = json.loads((HERE / "lock.json").read_text())
    if (
        inventory() != lock["hashes"]
        or lock["study"] != STUDY
        or lock["cutoff"] != r.cutoff()
    ):
        raise ValueError("lock")
    dev, te = roster()
    f = read("forecasts.csv.gz")
    m = read("models.csv")
    lab = read(
        "../equal_repeats/levels.csv.gz",
        usecols=UNIT + ["growth", "free_peak_min_uM", "result", "anchor"],
    )
    t = te.merge(f, on=KEY, validate="1:1").merge(lab, on=UNIT, validate="m:1")
    if (
        len(t) != lock["n"]
        or len(te) != len(t)
        or len(f) != len(t)
        or t.duplicated(KEY).any()
        or not t.pert_dose.le(t.free_peak_min_uM).eq(t.within).all()
    ):
        raise ValueError("inventory")
    methods = m[~m.earlier].method.tolist()
    np.testing.assert_allclose(t.First, t.direct, atol=1e-12)
    if (
        not t[methods].notna().all().all()
        or not t[OLDOUT].notna().all(axis=1).eq(t.common & ~t.single).all()
    ):
        raise ValueError("missing")
    t["hit"] = t.direct > r.cutoff()
    t["moved"] = t.replacement.ne(t.key)
    return dev, t, methods


def observed(data, cross):
    if data.single.any():
        raise ValueError("incomplete repeats")
    y = data.assign(sq=data.direct**2, one=1)
    fields = ["sq", "direct", "hit", "one"]
    rest = y.groupby(BIN)[fields].transform("sum")
    own = (
        y.groupby([*BIN, "project"])[fields].transform("sum")
        if cross
        else y[fields].astype(float)
    )
    rest = rest - own
    yes = rest.one.gt(0)
    y = y[yes].copy()
    z = rest[yes]
    y["n"] = z.one.astype(int)
    y["observed"] = z.direct / z.one
    y["var"] = (z.sq / z.one - y.observed**2).clip(lower=0)
    y["next_pass"] = z.hit / z.one
    y["q"] = (
        y.n
        / y.groupby(BIN).n.transform("sum")
        / y.groupby(UNIT).side.transform("nunique")
        / y.groupby("key").pert_dose.transform("nunique")
    )
    np.testing.assert_allclose(y.q.groupby(y.key).sum(), 1)
    return y


def loss(y, methods):
    per = y[methods].sub(y.observed, axis=0).pow(2).add(y["var"], axis=0)
    weighted = per.mul(y.q, axis=0)
    return weighted.groupby([y.family, y.key]).sum()


def resample(fam, seed=SG, *, total=False):
    j = pd.Categorical(fam)
    n = len(j.categories)
    assert n > 0 and np.all(j.codes >= 0)
    rng = np.random.default_rng(seed)
    count = rng.multinomial(n, np.full(n, 1 / n), size=N)
    z = count[:, j.codes]
    return z if total else z / z.sum(axis=1)[:, None]


def flip(delta, labels):
    d = pd.Series(np.asarray(delta)).groupby(np.asarray(labels)).sum().to_numpy()
    d = d[d != 0]
    if not len(d):
        return 1.0
    original = abs(d.sum())
    mx = original - max(1e-15, original * 1e-12)
    if len(d) <= 16:
        draws = np.array(list(itertools.product([-1, 1], repeat=len(d))))
        return float(np.mean(np.abs(draws @ d) >= mx))
    rng = np.random.default_rng(SG)
    count = 0
    for _ in range(50):
        p = 2 * rng.integers(2, size=(1000, len(d)), dtype=np.int8) - 1
        count += int((np.abs(p @ d) >= mx).sum())
    return (count + 1) / 50001


def limits(values):
    return np.quantile(values, [0.025, 0.975], axis=0)


def uncertainty(a, tag, methods):
    fam = a.index.get_level_values("family")
    x = a[methods].to_numpy()
    boot = resample(fam) @ x
    rows = []
    contrasts = [(k, BASE) for k in methods if k != BASE]
    for seed, p in zip(SEEDS, PG, strict=True):
        for b in [
            "Profile",
            RIDGE,
            "Uniform / " + str(seed),
            "Gaussian / " + str(seed),
            "ParticleGAN measured / " + str(seed),
            "Example average / " + str(seed),
        ]:
            contrasts.append((p, b))
    contrasts += [
        ("Profile", "Shuffled pattern"),
        ("Profile", "Profile measured"),
        ("Profile", "First and level"),
        ("Reference", "Measured only"),
    ]
    for k, b in contrasts:
        i, j = methods.index(k), methods.index(b)
        improve = x[:, j] - x[:, i]
        m = np.mean(improve)
        l, h = limits(boot[:, j] - boot[:, i]) if fam.nunique() > 1 else (None, None)
        p = (
            flip(improve, fam)
            if (k, b) == ("Profile", BASE)
            and tag["panel"] == HIGH
            and tag["roster"] == MAIN
            and tag["pairing"] == SAME
            and tag["side"] == "both"
            else None
        )
        denom = x[:, j].mean()
        rows.append(
            dict(
                **tag,
                method=k,
                baseline=b,
                drugs=len(fam),
                families=fam.nunique(),
                gain=m,
                low=l,
                high=h,
                reduction=m / denom if denom else None,
                p=p,
            )
        )
    return rows


def paired(z):
    result = first(z)
    right = z.sort_values(["rank", "rna_plate"])
    f = result[BIN + ["rna_plate", "project"]].rename(
        columns={"rna_plate": "first_plate", "project": "first_project"}
    )
    right = right.merge(f, on=BIN, validate="m:1")
    right = right[right.rna_plate != right.first_plate].drop_duplicates(BIN)
    parts = ["rna_plate", "project", "direct", "hit"]
    x = result.merge(
        right[BIN + parts].rename(columns={k: "second_" + k for k in parts}),
        on=BIN,
        validate="1:1",
    )
    if (
        x.rna_plate.eq(x.second_rna_plate).any()
        or len(x) != len(result)
        or x.key.duplicated().any()
    ):
        raise ValueError("paired")
    x["repeat"] = x.hit & x.second_hit
    return x


def rank(z, methods, panel):
    # Confirm the committed top tens first. Unconditional and positive-first budgets differ.
    fixed = read("choices.csv").fillna("")
    want = fixed[fixed.panel == panel].reset_index(drop=True)
    got = choices(z, methods).assign(panel=panel)
    pd.testing.assert_frame_equal(got, want, check_dtype=False)
    ix = z.set_index("key")
    weights = resample(z.family, total=True)
    ranked = []
    for mode, s in want.groupby("budget", sort=False):
        lists = {
            row.method: row.keys.split("|") if row.keys else []
            for row in s.itertuples()
        }
        ref = set(lists[BASE])
        for method, keys in lists.items():
            pack = ix.loc[keys]
            if len(keys) != len(set(keys)) or len(keys) > 10:
                raise ValueError("budget")
            gap = z.repeat * (
                z.key.isin(keys).astype(int) - z.key.isin(ref).astype(int)
            )
            lo, hi = (
                limits(weights @ gap.to_numpy())
                if z.family.nunique() > 1
                else (None, None)
            )
            ranked.append(
                {
                    "panel": panel,
                    "budget": mode,
                    "method": method,
                    "drugs": len(z),
                    "first_hits": int(z.hit.sum()),
                    "double": int(z.repeat.sum()),
                    "n": len(pack),
                    "both": int(pack.repeat.sum()),
                    "missed": int(z.repeat.sum() - pack.repeat.sum()),
                    "clear": int((pack.repeat & pack.growth.eq("clear")).sum()),
                    "warnings": int((pack.repeat & pack.growth.eq("warning")).sum()),
                    "earlier_level_fit": int((pack.repeat & pack.within).sum()),
                    "shared": len(ref & set(keys)),
                    "diff": int(gap.sum()),
                    "low": lo,
                    "high": hi,
                    "positive_names": "|".join(pack.loc[pack.repeat, "name"]),
                }
            )
    return ranked


def by_panel(z, methods, tag):
    y = observed(z, tag["pairing"] == OTHER)
    if y.empty:
        return [], [], [], None
    a = loss(y, methods)
    stats = []
    for m in methods:
        stats.append(
            dict(
                **tag,
                method=m,
                drugs=len(a),
                families=a.index.get_level_values("family").nunique(),
                levels=y.groupby(UNIT).ngroups,
                plates=y.rna_plate.nunique(),
                pairs=int(y.n.sum()),
                positive_drugs=y[y.hit & y.next_pass.gt(0)].key.nunique(),
                shuffled=float(np.average(y.moved, weights=y.q)),
                mse=float(a[m].mean()),
                rmse=float(np.sqrt(a[m].mean())),
            )
        )
    delta = uncertainty(a, tag, methods)
    q = (
        y[KEY + ["q", "n", "observed", "var", "hit", "next_pass"]].assign(**tag)
        if tag["roster"] == MAIN and tag["pairing"] == SAME and tag["side"] == "both"
        else None
    )
    return stats, delta, a.reset_index().assign(**tag), q


def write_results(verify):
    _dev, t, methods = load()
    sets = []
    comparisons = []
    budgets = []
    pairs = []
    detail = []
    turns = []
    repeats = t[~t.single].copy()
    for scope, data, labels in [
        (MAIN, repeats[repeats.common], methods + OLDOUT),
        (ALL, repeats, methods),
    ]:
        for panel, s in panels(data):
            if scope == MAIN:
                p = paired(s)
                pairs.append(
                    p[
                        KEY
                        + [
                            "name",
                            "family",
                            "project",
                            "direct",
                            "hit",
                            "second_rna_plate",
                            "second_project",
                            "second_direct",
                            "second_hit",
                            "repeat",
                            "growth",
                            "within",
                            "free_peak_min_uM",
                            *FAVORITES,
                        ]
                    ].assign(panel=panel)
                )
                budgets.extend(rank(p, labels, panel))
            for side, frame in [
                ("both", s),
                ("0", s[s.side == 0]),
                ("1", s[s.side == 1]),
            ]:
                for name in [SAME, OTHER] if side == "both" else [SAME]:
                    tags = {
                        "roster": scope,
                        "panel": panel,
                        "side": side,
                        "pairing": name,
                    }
                    stats, comp, a, q = by_panel(frame, labels, tags)
                    if not stats:
                        continue
                    sets.extend(stats)
                    comparisons.extend(comp)
                    if side == "both" and name == SAME:
                        detail.append(a)
                    if q is not None:
                        turns.append(q)
    info = t[t.single]
    single = info[
        KEY
        + [
            "name",
            "family",
            "result",
            "direct",
            "hit",
            "growth",
            "free_peak_min_uM",
            "common",
            *FAVORITES,
        ]
    ].sort_values(["key", "pert_dose"])
    files = {
        "counts.csv": pd.DataFrame(sets),
        "contrasts.csv": pd.DataFrame(comparisons),
        "ranks.csv": pd.DataFrame(budgets),
        "one_plate.csv": single,
        "held.csv.gz": pd.concat(pairs, ignore_index=True),
        "loss.csv.gz": pd.concat(detail, ignore_index=True),
        "turns.csv.gz": pd.concat(turns, ignore_index=True),
    }
    for f, rows in files.items():
        write(f, rows, verify)
    cmp = files["contrasts.csv"]
    a = cmp[
        (cmp.method == "Profile")
        & (cmp.baseline == BASE)
        & (cmp.roster == MAIN)
        & (cmp.side == "both")
        & (cmp.pairing == SAME)
    ]
    print(
        STUDY,
        a[["panel", "drugs", "reduction", "low", "high", "p"]].to_string(index=False),
    )
    print(
        "single levels in range",
        len(single),
        "positives",
        single.hit.sum(),
        "drugs",
        single.key.nunique(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    write_results(p.parse_args().check)
