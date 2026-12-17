"""Reveal test contrasts only after verifying hashes of all locked predictions."""

import argparse
import json

import numpy as np
import pandas as pd

from lock import hashes, inputs_for
from matches import historic, scopes
from selective import (
    COV,
    HERE,
    PG,
    RAW,
    STUDY,
    digest,
    local,
    predict,
    read,
    rules,
    save,
)

# isort: split
from catalog import inventory, panel, signals
from inputs import relevant

PRIMARY = ["High", "Lower", "Blood", "Blood and growth"]
SMALL = [
    "Growth at high",
    "High moved",
    "High other project",
    "Lower moved",
    "Lower other project",
    "Blood moved",
]
METHODS = [
    *RAW,
    "Agreement",
    "Raw pattern",
    "Solvent pattern",
    "Ridge",
    "Measured ridge",
    "Mean",
    "Other cells",
    "CellGemma measured",
    "CellGemma generated",
    *PG,
]
DRAWS = 2000


def verify():
    lock = json.loads((HERE / "lock.json").read_text())
    if lock["study"] != STUDY or any(
        digest(f) != sha for f, sha in lock["files"].items()
    ):
        raise ValueError("Broken lock")
    t = local("cases.csv.gz")
    w = rules(check=True)
    p = predict(inputs_for(t), w)
    if (
        len(t) != lock["rows"]
        or list(p) != lock["columns"]
        or hashes(p) != lock["predictions"]
    ):
        raise ValueError("Prediction hashes")
    return t, p


def outcomes(t, check):
    y = np.full((len(t), 3), np.nan)
    for other in [False, True]:
        f = t[t.group.eq("History").eq(other) & (t.group.ne("Separate") | t.repeat)]
        m = historic() if other else inventory(panel(), False)
        k = relevant(f, [("left", "t1"), ("right", "t2")])
        v = signals(m, other, k)
        for r in f.itertuples():
            if {r.a, r.b} & {r.t1, r.t2} or (r.t1 != r.t2) != r.repeat:
                raise ValueError("Invalid targets")
            y[r.Index, :2] = (v[r.left, r.dose, r.t1] - v[r.right, r.dose, r.t2])[
                [0, 2]
            ]
    z = read("borrow_cells/profiles.csv", ["key", "role", "used", "direct"])
    ex = z[z.role.eq("listed") & z.used.gt(0)].set_index("key").direct.astype(float)
    ext = t[t.external]
    y[ext.index, 2] = ext.left.map(ex) - ext.right.map(ex)
    if not np.array_equal(
        np.isfinite(y[:, 0]), t.group.ne("Separate") | t.repeat
    ) or not np.array_equal(np.isfinite(y[:, 2]), t.external):
        raise ValueError("Missing targets")
    fresh = t.assign(original=y[:, 0], corrected=y[:, 1], transfer=y[:, 2])
    save("outcomes.csv.gz", fresh[["original", "corrected", "transfer"]], check)
    return fresh


class Cases:
    def __init__(self, t, p, label):
        self.p = p.loc[t.index]
        self.methods = list(p)
        self.y = np.sign(t[label].to_numpy())
        self.hit = 0.5 + 0.5 * self.y[:, None] * np.sign(self.p.to_numpy())
        self.external = label == "transfer"
        self.num = len(t)

        def codes(cols):
            return pd.factorize(
                pd.concat([t[c] for c in cols], ignore_index=True), sort=True
            )[0].reshape(2, -1)

        self.drug = codes(["left", "right"])
        self.family = codes(["left_family", "right_family"])
        self.plates = codes(["t1", "t2"])
        self.dose = pd.factorize(t.dose, sort=True)[0]
        self.dose_key = self.drug * (self.dose.max() + 1) + self.dose
        self.dose_key = pd.factorize(self.dose_key.ravel(), sort=True)[0].reshape(2, -1)
        self.well = t.clear.to_numpy()
        self.fits = t.fit.to_numpy()
        self.id = pd.factorize(t.left + "|" + t.right)[0]
        self.order = np.argsort(-np.abs(self.p.to_numpy()), axis=0, kind="stable")
        self.pct_index = None
        self.weights = None

    def rows(self, name, pct):
        if pct == 100:
            return np.arange(self.num)
        return self.order[: (self.num * pct + 99) // 100, self.methods.index(name)]

    def balance(self, idx):
        # Each drug contributes equally over its retained levels and partners.
        drug = self.drug[:, idx].ravel()
        u = self.dose_key[:, idx].ravel()
        counts = np.bincount(u)
        first = np.full(len(counts), -1)
        first[u] = drug
        levels = np.bincount(first[first >= 0])
        w = (1 / (levels[drug] * counts[u])).reshape(2, -1).sum(axis=0)
        return w / w.sum()

    def assess(self, name, pct):
        idx = self.rows(name, pct)
        w = self.balance(idx)
        target = self.y[idx]
        score = self.hit[idx, self.methods.index(name)]
        n = len(np.unique(self.drug[:, idx]))
        plates = 0 if self.external else len(np.unique(self.plates[:, idx]))
        enough = (
            n >= 30
            and (self.external or plates >= 10)
            and target.min() < 0 < target.max()
        )
        record = {
            "method": name,
            "percent": pct,
            "eligible": self.num,
            "retained": len(idx),
            "pairs": len(np.unique(self.id[idx])),
            "drugs": n,
            "families": len(np.unique(self.family[:, idx])),
            "plates": plates,
            "left_higher": int((target > 0).sum()),
            "right_higher": int((target < 0).sum()),
            "growth": int(self.well[idx].sum()),
            "blood": int(self.fits[idx].sum()),
            "enough": bool(enough),
            "min_margin": float(abs(self.p[name].to_numpy()[idx]).min()),
            "accuracy": float(np.clip(w @ score, 0.0, 1.0)),
            "unweighted": float(score.mean()),
        }
        return idx, w, record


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
    a = outcomes(t, check)
    results = []
    ranges = []
    common = []
    totals = []
    selections = []
    groups = [
        ("Listed", a.group.eq("Listed")),
        ("History", a.group.eq("History")),
        ("Separate", a.repeat),
        ("External", a.external),
    ]
    for group, m in groups:
        sel = a[m]
        for scope, flag in scopes(sel).items():
            if group == "External" and scope not in (
                "High",
                "Growth at high",
                "Blood",
                "Blood and growth",
            ):
                continue
            if (
                scope not in PRIMARY
                and group == "History"
                and scope != "Growth at high"
            ):
                continue
            for label in (
                ["transfer"] if group == "External" else ["original", "corrected"]
            ):
                if label == "corrected" and scope not in PRIMARY:
                    continue
                sub = sel[flag & sel[label].notna()]
                meta = {"group": group, "scope": scope, "target": label}
                totals.append(
                    dict(
                        **meta,
                        eligible=len(sub),
                        drugs=len(set(sub.left) | set(sub.right)),
                    )
                )
                if not len(sub):
                    continue
                c = Cases(sub, p, label)
                obs = {}
                methods = (
                    c.methods if scope in PRIMARY and label != "corrected" else METHODS
                )
                for pct in COV:
                    raw = c.rows("Raw", pct)
                    shared = c.balance(raw)
                    for name in methods:
                        idx, _w, r = c.assess(name, pct)
                        obs[name, pct] = r
                        results.append(dict(**meta, **r))
                        if pct == 25:
                            common.append(
                                dict(
                                    **meta,
                                    method=name,
                                    eligible=c.num,
                                    retained=len(raw),
                                    on_raw=np.clip(
                                        shared @ c.hit[raw, c.methods.index(name)],
                                        0.0,
                                        1.0,
                                    ),
                                    on_own=r["accuracy"],
                                    also_raw=len(np.intersect1d(raw, idx)),
                                )
                            )
                            if (
                                scope in PRIMARY
                                and label != "corrected"
                                and name in RAW + PG
                            ):
                                selections.append(
                                    pd.DataFrame(
                                        {
                                            **meta,
                                            "method": name,
                                            "row": sub.index[idx],
                                            "sign": np.sign(
                                                p.loc[sub.index[idx], name].to_numpy()
                                            ).astype(int),
                                        }
                                    )
                                )
                if label != "corrected" and (
                    scope in PRIMARY
                    or scope in ("High moved", "High other project", "Growth at high")
                ):
                    ranges.extend(intervals(c, meta, obs, METHODS))
                if scope == "High" and label != "corrected":
                    print(
                        STUDY,
                        group,
                        c.num,
                        [
                            round(obs[k, q]["accuracy"], 3)
                            for k, q in [
                                ("Raw", 100),
                                ("Raw", 25),
                                ("Solvent", 25),
                                *((x, 25) for x in PG),
                            ]
                        ],
                        flush=True,
                    )
    save("counts.csv", pd.DataFrame(totals), check)
    save("performance.csv.gz", pd.DataFrame(results), check)
    save("ranges.csv", pd.DataFrame(ranges), check)
    save("same_pairs.csv", pd.DataFrame(common), check)
    save("quarter.csv.gz", pd.concat(selections, ignore_index=True), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    evaluate(p.parse_args().check)
