"""Check the second reading and repeat the same comparison without active drugs."""

import argparse
import itertools
import json

import numpy as np
import pandas as pd

from cohort import FULL, HERE, STUDY, digest, local, read, save, selective, source
from lock import BASE, OTHERS, values

# isort: split
from catalog import signals

DRAWS = 2000
RAW = BASE[:2]


def verify():
    info = json.loads((HERE / "lock.json").read_text())
    if info["study"] != STUDY or any(digest(f) != s for f, s in info["files"].items()):
        raise ValueError("Input changed")
    t = local("pairs.csv.gz")
    p = local("predictions.csv.gz")
    if len(t) != info["cases"] or len(t) != len(p) or p.models.sum() != info["models"]:
        raise ValueError("Cases")
    if not t.left_family.ne(t.right_family).all() or not t.left.lt(t.right).all():
        raise ValueError("Pair")
    for name in OTHERS:
        p[name] = pd.to_numeric(p[name].replace("", np.nan))
    return t, p


def hits(check):
    _, m, _ = source()
    u = local("measurements.csv")
    limits = read("individual_wells/cutoffs.csv").set_index("view").cutoff
    keys = {(r.key, r.dose, q) for r in u.itertuples() for q in r.sources.split("|")}
    raw = signals(m, False, keys)
    saved = []
    for r in u.itertuples():
        m = np.array([raw[r.key, r.dose, q] for q in r.sources.split("|")])
        p = m[:, 0] > float(limits.direct)
        g = m[:, 1] > float(limits.separate)
        saved.append(
            {
                "first": m[0, 0],
                "second": m[1, 0] if len(m) > 1 else "",
                "first_pattern": m[0, 1],
                "second_pattern": m[1, 1] if len(m) > 1 else "",
                "direct": int(p.sum()),
                "pattern": int(g.sum()),
                "both": int((p & g).sum()),
                "first_two": int((p & g)[:2].sum()) == 2,
                "first_two_direct": int(p[:2].sum()) == 2,
            }
        )
    q = pd.concat([u, pd.DataFrame(saved)], axis=1)
    save("levels.csv", q, check)
    summary = []
    for key, f in q.groupby("key"):
        info = {
            "key": key,
            "name": f.iloc[0]["name"],
            "levels": f.dose.nunique(),
            "repeated": f[f.plates.ge(2)].dose.nunique(),
        }
        for label in ("direct", "pattern", "both"):
            good = f[f[label].ge(2)]
            info[label + "_one"] = f[label].max() >= 1
            info[label + "_twice"] = len(good) > 0
            pairs = [
                (x, y)
                for x, y in itertools.combinations(good.itertuples(), 2)
                if x.cell == y.cell and max(x.dose, y.dose) >= 2 * min(x.dose, y.dose)
            ]
            info[label + "_two_levels"] = len(pairs) > 0
            info[label + "_distinct_growth"] = any(
                x.growth_level != y.growth_level for x, y in pairs
            )
        summary.append(info)
    res = pd.DataFrame(summary)
    save("individual.csv", res, check)
    print(
        STUDY,
        "drugs",
        len(res),
        "twice",
        int(res.both_twice.sum()),
        "two levels",
        int(res.both_two_levels.sum()),
    )


def solvent_units(t):
    z = read("individual_wells/solvent_wells.csv.gz")
    if z.duplicated(["rna_plate", "rna_well"]).any():
        raise ValueError("Duplicate solvent well")
    ids = {
        p: dict(zip(a.rna_well, a.direct))
        for p, a in z.sort_values("rna_well").groupby("rna_plate")
    }
    options = {}
    units = {}
    for n in [1, 2]:
        cols = [f"uid{n}", f"s{n}", f"t{n}", f"move{n}"]
        units[n] = list(t[cols].itertuples(index=False, name=None))
        for key in units[n]:
            if key in options:
                continue
            _, a, b, move = key
            options[key] = np.array(
                [
                    (x, y)
                    for p, x in ids[a].items()
                    for q, y in ids[b].items()
                    if (p != q) == move
                ],
                dtype=float,
            ).reshape(-1, 2)
    return options, units


def codes(t, names):
    return pd.factorize(pd.concat([t[n] for n in names], ignore_index=True), sort=True)[
        0
    ].reshape(2, -1)


def mass(drug):
    count = np.bincount(drug.ravel())
    w = (1 / count[drug]).sum(0)
    return w / w.sum()


def rate(drug, p, y, pct):
    take = selective.keep(p, pct)
    hit = 0.5 + 0.5 * np.sign(y[take]) * np.sign(p[take])
    return mass(drug[:, take]) @ hit


def control(t, p, check):
    main = t[t.set.eq("Primary") & t.swap.eq(0)]
    options, units = solvent_units(main)
    rng = np.random.default_rng(171218)
    draws = 1000
    sim = {}
    listing = []
    for k, pool in sorted(options.items()):
        n = len(pool)
        if n:
            sim[k] = pool[rng.integers(0, n, size=draws)]
        listing.append(
            {
                "uid": k[0],
                "source": k[1],
                "target": k[2],
                "moved": k[3],
                "control_options": n,
            }
        )
    save("controls.csv", pd.DataFrame(listing), check)
    mask = np.array([a in sim and b in sim for a, b in zip(units[1], units[2])])
    pairs = main[mask]
    delta = np.array(
        [sim[a] - sim[b] for a, b, use in zip(units[1], units[2], mask) if use]
    )
    rows = []
    dr = []
    for label, flag in [
        ("Matched", np.ones(len(pairs), bool)),
        ("New matched", pairs.new.to_numpy()),
    ]:
        z = pairs[flag]
        if not len(z):
            continue
        v = delta[flag]
        drug = codes(z, ["left", "right"])
        for pct in (100, 25):
            obs = rate(drug, p.loc[z.index, "Raw"].to_numpy(), z.actual.to_numpy(), pct)
            r = np.array([rate(drug, s[:, 0], s[:, 1], pct) for s in v.swapaxes(0, 1)])
            for i, value in enumerate(r):
                dr.append(
                    {"scope": label, "percent": pct, "draw": i, "accuracy": value}
                )
            low, high = np.quantile(r, [0.025, 0.975])
            rows.append(
                {
                    "scope": label,
                    "percent": pct,
                    "eligible": len(z),
                    "drugs": len(np.unique(drug)),
                    "observed": obs,
                    "control_mean": r.mean(),
                    "low": low,
                    "high": high,
                    "at_least": float((r >= obs).mean()),
                }
            )
    save("background.csv", pd.DataFrame(rows), check)
    save("draws.csv.gz", pd.DataFrame(dr), check)
    return pairs.index


class Cases:
    def __init__(self, t, p, methods):
        self.p = p.loc[t.index, methods].to_numpy()
        if not np.isfinite(self.p).all():
            raise ValueError("Unknown scores")
        self.methods = methods
        self.num = len(t)
        self.external = False
        self.actual = np.sign(t.actual.to_numpy())
        self.hit = 0.5 + 0.5 * np.sign(self.p) * self.actual[:, None]
        self.drug = codes(t, ["left", "right"])
        self.family = codes(t, ["left_family", "right_family"])
        self.plates = codes(t, ["t1", "t2"])

    def rows(self, name, pct):
        return selective.keep(self.p[:, self.methods.index(name)], pct)

    def balance(self, idx):
        return mass(self.drug[:, idx])

    def score(self, name, pct):
        idx = self.rows(name, pct)
        w = self.balance(idx)
        n = len(np.unique(self.drug[:, idx]))
        plates = len(np.unique(self.plates[:, idx]))
        g = self.actual[idx]
        score = self.hit[idx, self.methods.index(name)]
        return {
            "method": name,
            "percent": pct,
            "eligible": self.num,
            "retained": len(idx),
            "drugs": n,
            "families": len(np.unique(self.family[:, idx])),
            "plates": plates,
            "accuracy": float(np.clip(w @ score, 0, 1)),
            "unweighted": float(score.mean()),
            "enough": bool(n >= 30 and plates >= 10 and g.min() < 0 < g.max()),
        }


def draws(ids, a, draws=DRAWS):
    # The same cluster receives the same factor in every rule and in either position.
    u = ids.max() + 1
    x = np.minimum(ids[0], ids[1])
    y = np.maximum(ids[0], ids[1])
    unique, labels = np.unique(x * u + y, return_inverse=True)
    left = unique // u
    right = unique % u
    mat = np.zeros((len(unique), a.shape[1]))
    np.add.at(mat, labels, a)
    rng = np.random.default_rng(1712)
    out = []
    for k in range(0, draws, 128):
        v = rng.exponential(size=(min(draws - k, 128), u))
        m = v[:, left]
        diff = left != right
        m[:, diff] *= v[:, right[diff]]
        out.append(m @ mat)
    return np.vstack(out)


def intervals(c, meta, observed, methods):
    result = []
    n = len(methods)
    a = np.zeros((c.num, 4 * n))
    for i, name in enumerate(methods):
        for j, pct in enumerate([100, 25]):
            idx = c.rows(name, pct)
            w = c.balance(idx)
            a[idx, i + n * j] = w
            a[idx, i + n * (j + 2)] = w * c.hit[idx, c.methods.index(name)]
    axes = [("Family", c.family)]
    if not c.external:
        axes.append(("Target plates", c.plates))
    for axis, ids in axes:
        x = draws(ids, a)
        scores = x[:, 2 * n :] / x[:, : 2 * n]
        simple = np.max(scores[:, n : n + 2], axis=1)
        for i, name in enumerate(methods):
            full = scores[:, i]
            s = scores[:, n + i]
            r = observed[name, 25]
            row = {**meta, **r, "axis": axis}
            delta = r["accuracy"] - observed[name, 100]["accuracy"]
            gain = r["accuracy"] - max(observed[m, 25]["accuracy"] for m in RAW)
            row.update(
                all_accuracy=observed[name, 100]["accuracy"],
                over_all=delta,
                over_simple=gain,
            )
            for key, val in (
                ("all", full),
                ("quarter", s),
                ("over_all", s - full),
                ("over_simple", s - simple),
            ):
                lo, hi = np.quantile(val, [0.025, 0.975])
                row[key + "_low"] = lo
                row[key + "_high"] = hi
            row["usable"] = (
                r["enough"]
                and r["accuracy"] >= 0.7
                and row["quarter_low"] > 0.5
                and row["over_all_low"] > 0
            )
            row["beats_simple"] = (
                row["usable"] and gain >= 0.02 and row["over_simple_low"] > 0
            )
            result.append(row)
    return result


def evaluate(check=False):
    t, p = verify()
    old = values(t)
    repeat = values(t, "t")
    t = t.assign(actual=repeat[:, 0, 0] - repeat[:, 1, 0])
    if not np.array_equal(old[:, 0, 0] - old[:, 1, 0], p.Raw):
        raise ValueError("Changed first reading")
    save(
        "outcomes.csv.gz",
        pd.DataFrame(
            {
                "first_left": old[:, 0, 0],
                "first_right": old[:, 1, 0],
                "second_left": repeat[:, 0, 0],
                "second_right": repeat[:, 1, 0],
                "actual": t.actual,
            }
        ),
        check,
    )
    hits(check)
    available = control(t, p, check)
    main = t[t.set.eq("Primary") & t.swap.eq(0)]
    members = {s: t[t.set.eq(s) & t.swap.eq(0)] for s in FULL}
    members.update(
        {
            "New": main[main.new],
            "Four plates": main[main.four],
            "Positions changed": main[main.moved],
            "Projects changed": main[main.different],
            "Matched": main.loc[available],
            "New matched": main[main.index.isin(available) & main.new],
        }
    )
    for j in range(1, 4):
        members[f"Swap {j}"] = t[t.set.eq("Primary") & t.swap.eq(j)]
    scores = []
    bounds = []
    coverage = []
    selected = []
    for scope, table in members.items():
        for allowed in [False, True]:
            z = table[p.loc[table.index, "models"]] if allowed else table
            methods = BASE + OTHERS if allowed else BASE
            meta = {"scope": scope, "panel": "Models" if allowed else "All"}
            coverage.append(
                dict(
                    **meta,
                    eligible=len(z),
                    drugs=len(set(z.left) | set(z.right)),
                    same_dose=int(z.d1.eq(z.d2).sum()),
                    new=int(z.new.sum()),
                    targets=len(set(z.t1) | set(z.t2)),
                )
            )
            if not len(z):
                continue
            c = Cases(z, p, methods)
            all_scores = {}
            for name, pct in itertools.product(methods, [100, 25]):
                s = c.score(name, pct)
                all_scores[name, pct] = s
                scores.append(dict(**meta, **s))
                if pct == 25 and scope in ("Primary", "New", "Exact"):
                    idx = c.rows(name, pct)
                    selected.append(
                        pd.DataFrame(
                            {
                                **meta,
                                "method": name,
                                "row": z.index[idx],
                                "prediction": np.sign(p.loc[z.index[idx], name])
                                .astype(int)
                                .to_numpy(),
                            }
                        )
                    )
            bounds.extend(intervals(c, meta, all_scores, methods))
            if not allowed and scope in ("Primary", "New", "Exact"):
                print(
                    STUDY,
                    scope,
                    len(z),
                    [round(all_scores["Raw", pct]["accuracy"], 3) for pct in [100, 25]],
                )
    save("panels.csv", pd.DataFrame(coverage), check)
    save("accuracy.csv", pd.DataFrame(scores), check)
    save("ranges.csv", pd.DataFrame(bounds), check)
    save("quarter.csv.gz", pd.concat(selected, ignore_index=True), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    evaluate(p.parse_args().check)
