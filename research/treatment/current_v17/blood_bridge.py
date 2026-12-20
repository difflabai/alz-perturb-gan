"""Choose ten without reading an OP3 response. Hold out whole families in the search."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import blood_axes as ba
import blood_choose as ch
import blood_second as bs
from blood_second import DEST, LUNG, bd, cd
from v17 import HERE, VERSION, WHEEL_SHA256

sys.path.insert(0, str(LUNG / "measurement_plan"))
import proposal_model as proposal

ORDER = tuple(ch.MAIN[:-1])
TAGS = tuple(f"{space}_{k}" for space in bs.SPACES for k in ba.COMMON)
FEATURES = (*ORDER, *TAGS)
SEEDS = (22, 251)
TRAIN = 20261221
MIX = "paired"
PROPOSE = "search"
SINGLES = ("single", "starter", "elite")
VARIANTS = ("retained", "forced", "random", "local")
SEARCH = (
    *SINGLES,
    PROPOSE,
    "forced",
    "random",
    "local",
    "retained_22",
    "retained_251",
    "forced_22",
    "forced_251",
)
ALL = ("proxy", "even", "odd", "near", "exact")
ARM = "v21-linear"
TRACES = DEST / "attempts"
FULL = ORDER[0]
LIND = "landmark_generated"
LINC = "landmark_complete"
SIMPLE = (
    *ch.MAIN,
    *TAGS,
    "uniform",
    "six",
    MIX,
    "observed_pair",
    "paired_expanded",
    "observed_expanded",
)
GROUPS = (*SIMPLE, *SEARCH)


def ranked(a):
    if a.ndim != 2 or not np.isfinite(a).all() or len(a) < 2:
        raise ValueError("Missing feature")
    return rankdata(a, axis=0, method="average") / len(a)


def rows(kept, mask, x, scope, roster):
    """Keep an equal share per cell line even when the number of runs differs."""
    if not kept.index.equals(pd.RangeIndex(len(kept))) or len(x) != len(kept):
        raise ValueError("Bad matrix")
    use = kept
    if scope == "exact":
        use = use[use.exact]
    if scope in ("even", "odd", "proxy"):
        use = kept[kept.inchikey.isin(roster.loc[roster.proxy, "inchikey"])]
        if scope != "proxy":
            use = use[use.side.eq(int(scope == "odd"))]
    elif scope != "exact" and scope != "near":
        raise ValueError("Unknown scope")
    panel = roster.set_index("inchikey", verify_integrity=True)
    target = panel.index[panel[scope if scope in ("near", "exact") else "proxy"]]
    if set(target) != set(use.inchikey) or len(target) < 10:
        raise ValueError("Coverage mismatch")
    z = ba.unit(x[use.index][:, mask])
    weight = (
        1 / use.groupby(["inchikey", "cell_iname"]).row.transform("size").to_numpy()
    )
    n = use.groupby("inchikey").cell_iname.transform("nunique").to_numpy()
    u = np.zeros((len(target), z.shape[1]))
    pos = target.get_indexer(use.inchikey)
    np.add.at(u, pos, z * (weight / n)[:, None])
    np.testing.assert_allclose(np.bincount(pos, weights=weight / n), 1.0)
    return target, u


def views(inputs):
    panel, kept, x, genes = inputs
    out = {}
    for scope in ALL:
        for space in bs.SPACES:
            mask = (
                genes.landmark
                if space == "landmark"
                else pd.Series(True, index=genes.index)
            )
            keys, v = rows(kept, mask.to_numpy(), x, scope, panel)
            out[scope, space] = (keys, genes.gene[mask], v)
    return out


def features(views, scope, n, axes, orders):
    keys = views[scope, bs.SPACES[0]][0]
    result = (
        orders[(orders.train == n) & orders.method.isin(ORDER)]
        .pivot(index="inchikey", columns="method", values="forecast")
        .loc[keys, list(ORDER)]
    )
    for k in bs.SPACES:
        ids, genes, mat = views[scope, k]
        if not ids.equals(keys):
            raise ValueError("Cross-panel mismatch")
        for tag in ba.COMMON:
            v = axes.loc[genes, f"{n}_full_{tag}"].values
            result[k + "_" + tag] = ch.opposition(mat, v)
    if (
        not result.index.equals(keys)
        or tuple(result.columns) != FEATURES
        or not np.isfinite(result.to_numpy()).all()
    ):
        raise ValueError("Bad proxy data")
    return result


def simplex(z):
    """Euclidean projection onto the unit simplex, one row at a time."""
    if z.ndim != 2 or z.shape[1] != 16 or not np.isfinite(z).all():
        raise ValueError("Invalid proposal")
    u = -np.sort(-z, axis=1)
    shift = (u.cumsum(1) - 1.0) / np.arange(1, 17)
    pos = (u > shift).sum(1) - 1
    out = np.maximum(z - shift[np.arange(len(z)), pos, None], 0.0)
    np.testing.assert_allclose(out.sum(1), 1, atol=1e-12)
    return out


def proxy(x, y):
    if not x.index.equals(y.index):
        raise ValueError("Unpaired views")
    # Each target uses the opposite lines of the same compound.
    data = [
        (ranked(a.to_numpy()), ba.unit(rankdata(b[LINC]))) for a, b in [(x, y), (y, x)]
    ]

    def score(w):
        gains = []
        for a, goal in data:
            pred = rankdata(w @ a.T, axis=1)
            gains.append(ba.unit(pred) @ goal)
        return np.mean(gains, axis=0)

    return score


def one_fold(even, odd, fold):
    if len(even) < 20:
        raise ValueError("Small training group")
    score = proxy(even, odd)
    start = np.vstack(
        [
            np.eye(16),
            np.full((1, 16), 1 / 16),
            np.random.default_rng(TRAIN + fold).dirichlet(np.ones(16), 239),
        ]
    )
    scores = score(start)
    best = np.argsort(-scores, kind="stable")[:24]
    w = start[best]
    top = scores[best[0]]
    center = w.mean(0)
    scale = max(abs(w - center).max(), 1e-6)
    example = (w - center) / scale
    return score, scores, best, w, top, center, scale, example


def attempt(z, seed, path, refit, check):
    digest = bs.digest(z)
    if refit:
        trial = proposal.train(z, seed, ARM)
        trial["training_examples"] = digest
        cd.publish(path, trial, check)
    data = json.loads(path.read_text())
    if (
        data["training_examples"] != digest
        or data["seed"] != seed
        or data["release"] != VERSION
        or data["wheel"] != WHEEL_SHA256
        or data["arm"] != ARM
    ):
        raise ValueError("Wrong proposal state")
    if data["status"] != "completed" or [r["step"] for r in data["steps"]] != [
        0,
        300,
        750,
        1200,
    ]:
        raise ValueError("Failed proposal. Retain this attempt.")
    return data


def optimize(even, odd, n, fold, refit, check):
    score, scores, best, w, top, center, scale, example = one_fold(even, odd, fold)
    result = {
        "single": np.eye(16)[scores[:16].argmax()],
        "starter": w[0],
        "elite": center,
    }
    details = []
    for seed in SEEDS:
        data = attempt(
            example, seed, TRACES / f"study{n}-{fold}-{seed}.json", refit, check
        )
        rng = np.random.default_rng([TRAIN, fold, seed])
        batch = {
            "random": rng.dirichlet(np.ones(16), 24),
            "local": simplex(
                w[rng.integers(0, len(w), size=24)]
                + rng.normal(size=w.shape) * w.std(0)
            ),
        }
        for item in data["steps"]:
            raw = np.array(item["raw"])
            if raw.shape != w.shape:
                raise ValueError("Wrong job")
            batch["step_" + str(item["step"])] = simplex(raw * scale + center)
        for name, v in batch.items():
            criterion = score(v)
            pos = int(criterion.argmax())
            better = bool(criterion[pos] > top)
            details.append(
                {
                    "train": n,
                    "fold": fold,
                    "seed": seed,
                    "source": name,
                    "compounds": len(even),
                    "best_single": int(scores[:16].argmax()),
                    "best_starter": int(best[0]),
                    "starter": top,
                    "proposed": criterion[pos],
                    "improved": better,
                    "unique": len(np.unique(v, axis=0)),
                }
            )
            if name in ("random", "local", "step_1200"):
                key = "retained" if name == "step_1200" else name
                result[f"{key}_{seed}"] = v[pos] if better else w[0]
                if key == "retained":
                    result[f"forced_{seed}"] = v[pos]
    for k in VARIANTS:
        result[PROPOSE if k == "retained" else k] = np.mean(
            [result[f"{k}_{s}"] for s in SEEDS], axis=0
        )
    return {k: result[k] for k in SEARCH}, details


def fit_all(panel, inputs, n, refit, check):
    even, odd = inputs["even"], inputs["odd"]
    if not even.index.equals(odd.index) or not even.index.equals(
        panel.index[panel.proxy]
    ):
        raise ValueError("Wrong training order")
    scans = []
    weights = []
    splits = []
    for i in range(5):
        train = panel.proxy & panel.fold.ne(i)
        held = panel.fold.eq(i) & panel.near
        if not held.any() or set(panel.family[train]) & set(panel.family[held]):
            raise ValueError("Family overlap")
        keys = panel.index[train]
        w, details = optimize(even.loc[keys], odd.loc[keys], n, i, refit, check)
        for method, v in w.items():
            if np.min(v) < 0 or abs(v.sum() - 1) > 1e-10:
                raise ValueError("Invalid weights")
            weights.append(
                dict(
                    train=n,
                    fold=i,
                    method=method,
                    **dict(zip(FEATURES, v, strict=True)),
                )
            )
        for row in details:
            row.update(
                held=int(held.sum()), families=int(panel.family[train].nunique())
            )
        scans.extend(details)
        splits.append(w)
        print(n, i, "fold completed", flush=True)
    return scans, weights, splits


def rank_lists(panel, inputs, n, splits):
    result = []
    for scope in ["near", "exact", "proxy"]:
        raw = inputs[scope]
        z = pd.DataFrame(ranked(raw.to_numpy()), index=raw.index, columns=FEATURES)
        s = panel.loc[z.index]
        values = {k: z[k] for k in FEATURES}
        values.update(
            alphabetical=pd.Series(
                -s.drug.str.casefold().rank(method="dense").to_numpy(), index=z.index
            )
        )
        values.update(
            uniform=z.mean(1),
            six=z[
                [
                    "direct",
                    "complete",
                    "landmark_direct",
                    LINC,
                    "expanded_direct",
                    "expanded_complete",
                ]
            ].mean(1),
            paired=(z[FULL] + z[LIND]) / 2,
            observed_pair=(z.direct + z[LINC]) / 2,
            paired_expanded=(z[FULL] + z.expanded_generated) / 2,
            observed_expanded=(z.direct + z.expanded_complete) / 2,
        )
        for k in SEARCH:
            weights = np.stack([splits[int(i)][k] for i in s.fold])
            values[k] = np.sum(z.values * weights, axis=1)
        if set(values) != set(GROUPS):
            raise ValueError("Missing list")
        for k in GROUPS:
            t = s[["drug", "family", "fold"]].copy()
            t["score"] = values[k]
            t = t.reset_index().sort_values(
                ["score", "inchikey"], ascending=[False, True], ignore_index=True
            )
            if not np.isfinite(t.score).all():
                raise ValueError("Missing score")
            t["rank"] = np.arange(len(t)) + 1
            result.append(
                t.assign(picked=t["rank"] <= ch.N, scope=scope, train=n, method=k)
            )
    return pd.concat(result, ignore_index=True)


def hashes():
    names = [
        "blood_second.py",
        "blood_bridge.py",
        "BLOOD_SECOND_PLAN.md",
        "blood/choices.json",
        "blood/directions.json",
        "blood/forecast.json",
        "blood/compounds.csv",
        "three_base.py",
    ]
    common = {k: cd.stamp(HERE / k) for k in names}
    for k in ["measurement_plan/proposal_model.py", "repurpose/release.py", *bs.STAMPS]:
        common["shared/" + k] = cd.stamp(LUNG / k)
    for k in [
        "cohort.csv",
        "levels.csv.gz",
        "source.json",
        "other_projects.csv",
        "exposure.csv",
        "panel.csv",
        "orders.csv.gz",
        "picks.csv",
        "search.csv",
        "weights.csv",
        "features.csv.gz",
    ]:
        common["second/" + k] = cd.stamp(DEST / k)
    for k in sorted(TRACES.glob("*.json")):
        common["attempts/" + k.name] = cd.stamp(k)
    return common


def run(folder, check, refit):
    data = bs.panels(folder, True)
    x = views(data)
    panel = data[0].set_index("inchikey", verify_integrity=True)
    axes, c, _, orders, _ = ch.frozen()
    np.testing.assert_array_equal(c.inchikey, panel.index)
    if (
        cd.stamp(LUNG / "measurement_plan/proposal_model.py")
        != "6c95369be6d4262192bcd7d8c65a060e102592705268985c464000e6bf7ee935"
    ):
        raise ValueError("Different optimizer")
    scans, weights, lists, stored = [], [], [], []
    for n in bd.TRAIN:
        raw = {name: features(x, name, n, axes, orders) for name in ALL}
        stored.extend(
            [
                t.rename_axis("inchikey").reset_index().assign(scope=k, train=n)
                for k, t in raw.items()
            ]
        )
        trace, w, splits = fit_all(panel, raw, n, refit, check)
        scans.extend(trace)
        weights.extend(w)
        lists.append(rank_lists(panel, raw, n, splits))
    out = pd.concat(lists, ignore_index=True)
    if len(list(TRACES.glob("*.json"))) != 10 * len(bd.TRAIN):
        raise ValueError("Missing search")
    for key, t in [
        ("features.csv.gz", pd.concat(stored, ignore_index=True)),
        ("orders.csv.gz", out),
        ("picks.csv", out[out.picked]),
        ("search.csv", pd.DataFrame(scans)),
        ("weights.csv", pd.DataFrame(weights)),
    ]:
        bs.save(key, t, check)
    bs.save(
        "lock.json",
        {
            "planned": bs.PLAN[bd.STUDY],
            "version": VERSION,
            "wheel": WHEEL_SHA256,
            "sha256": hashes(),
        },
        check,
    )
    print("Fixed", len(lists) * 3 * len(GROUPS), "rankings", flush=True)


def frozen():
    v = json.loads((DEST / "lock.json").read_text())
    if (
        v["sha256"] != hashes()
        or v["planned"] != bs.PLAN[bd.STUDY]
        or v["version"] != VERSION
        or v["wheel"] != WHEEL_SHA256
    ):
        raise ValueError("Rankings changed")
    return bs.load("orders.csv.gz")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    p.add_argument("--refit", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check, a.refit)
