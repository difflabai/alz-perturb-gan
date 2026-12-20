"""Validate frozen disease scores on external measurements. Publish aggregate results only."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

import blood_axes as ba
import blood_data as bd
import blood_fit as bf
import blood_subsets as bs
from v17 import SEEDS

B = bd.B
S = bd.STUDY
N = 5000
PRIMARY = {"copd": "walk", "osteo": "post", "alz": "progression"}[S]
BASIC = ba.COMMON
PRIMARY_KEYS = [f"{n}_full_{k}" for n in bd.TRAIN for k in BASIC]


def read(g, folder, n, tpm=False):
    if n not in bd.TEST:
        raise ValueError("Unexpected evaluation")
    meta = bd.metadata(g, n)
    with np.load(bd.file(folder, n, tpm), allow_pickle=False) as z:
        np.testing.assert_array_equal(meta.index, z["ids"])
        data = pd.DataFrame(z["x"], columns=z["genes"], index=meta.index)
    if not np.isfinite(data).all().all():
        raise ValueError("Missing sample")
    return data, meta


def rho(x, y):
    z = x - x.mean(axis=-1, keepdims=True)
    w = y - y.mean(axis=-1, keepdims=True)
    return np.sum(z * w, axis=-1) / (
        np.linalg.norm(z, axis=-1) * np.linalg.norm(w, axis=-1)
    )


def residual(x, z):
    return x - z @ np.linalg.lstsq(z, x, rcond=None)[0]


def partial(x, y, c):
    z = np.column_stack([np.ones(len(c)), rankdata(c, axis=0)])
    xr = residual(rankdata(x, axis=0), z)
    yr = residual(rankdata(y), z)
    return rho(xr.T, yr)


def draws(group):
    rng = np.random.default_rng(bd.SEED)
    indices = [np.flatnonzero(group == v) for v in np.unique(group)]
    return np.hstack([rng.choice(i, size=(N, len(i)), replace=True) for i in indices])


def discrimination(scores, y, idx, auc):
    # scores in samples x methods, idx in repeats x samples
    ys = y[idx]
    ordered = rankdata(scores.T[:, idx], axis=-1)
    if auc:
        n = ys.sum(-1)
        dif = (ordered * ys).sum(-1) - n * (n + 1) / 2
        return dif / (n * (ys.shape[1] - n))
    return rho(ordered, rankdata(ys, axis=-1))


def interval(scores, y, strata, auc):
    ids = draws(strata)
    return np.hstack(
        [discrimination(scores, y, ids[i : i + 250], auc) for i in range(0, N, 250)]
    )


def test(data, y, views, key, *, auc=True, strata=None, cov=None, extra=None):
    if isinstance(y, pd.Series) and not data.index.equals(y.index):
        raise ValueError("Mismatched outcome")
    y = np.asarray(y, dtype=float)
    if not data.index.is_unique or not np.isfinite(y).all():
        raise ValueError("Missing or repeated outcome")
    w = ba.unit(views.loc[data.columns].to_numpy().T)
    scores = data.to_numpy() @ w.T
    cols = list(views.columns)
    if extra is not None:
        for k, v in extra.items():
            cols.append(k)
            scores = np.column_stack([scores, v])
    if not np.isfinite(scores).all():
        raise ValueError("Score failure")
    ids = np.arange(len(y))
    estimates = discrimination(scores, y, ids, auc)
    if auc:
        if set(y) != {0, 1}:
            raise ValueError("Binary outcome required")
        np.testing.assert_allclose(
            estimates, [roc_auc_score(y, v) for v in scores.T], atol=1e-12
        )
    adj = (
        partial(scores, y, np.asarray(cov, float))
        if cov is not None
        else np.full(len(cols), np.nan)
    )
    if "lower_FEV1" in cols:
        adj[cols.index("lower_FEV1")] = np.nan
    table = pd.DataFrame(
        {
            "check": key,
            "method": cols,
            "genes": len(w[0]),
            "n": len(y),
            "positive": int(y.sum()) if auc else np.nan,
            "metric": "auc" if auc else "spearman",
            "estimate": estimates,
            "adjusted": adj,
        }
    )
    if key != PRIMARY:
        return table, []
    idx = np.stack([np.delete(ids, j) for j in ids])
    jack = discrimination(scores, y, idx, auc)
    table["leave_min"] = jack.min(1)
    table["leave_max"] = jack.max(1)
    b = interval(scores, y, y if auc else np.asarray(strata), auc)
    if not np.isfinite(b).all():
        raise ValueError("Undefined primary bootstrap")
    table["low"], table["high"] = np.quantile(b, [0.025, 0.975], axis=1)
    contrasts = []
    for n in bd.TRAIN:
        a = cols.index(f"{n}_full_generated")
        for method in ["direct", "projected", "complete"]:
            j = cols.index(f"{n}_full_{method}")
            low, high = np.quantile(b[a] - b[j], [0.025, 0.975])
            contrasts.append(
                {
                    "train": n,
                    "competitor": method,
                    "difference": estimates[a] - estimates[j],
                    "low": low,
                    "high": high,
                    "leave_min": (jack[a] - jack[j]).min(),
                    "leave_max": (jack[a] - jack[j]).max(),
                }
            )
    return table, contrasts


def lung(g, folder, axes):
    data, m = read(g, folder, bd.EVAL)
    z = m[
        [
            "gender",
            "finalgold",
            "smokcignow",
            "age_enroll",
            "bmi",
            "ats_packyears",
            "fev1pp_utah",
            "distwalked",
        ]
    ].apply(pd.to_numeric, errors="coerce")
    cases = z.finalgold.isin([1, 2, 3, 4])
    former = cases & z.smokcignow.eq(0)
    current = cases & z.smokcignow.eq(1)
    comparison = former | (z.finalgold.eq(0) & z.smokcignow.eq(0))
    base = ["age_enroll", "gender", "bmi", "ats_packyears", "fev1pp_utah"]
    for key, mask, n in [
        ("walk", former, 67),
        ("positive_distance", former & z.distwalked.gt(0), 64),
        ("current_smoking", current, 17),
    ]:
        a = z[mask]
        if len(a) != n or a.isna().any().any():
            raise ValueError("Unexpected cases")
        yield test(
            data[mask],
            -a.distwalked,
            axes,
            key,
            auc=False,
            cov=a[base].values,
            strata=a.gender,
            extra={"lower_FEV1": -a.fev1pp_utah.values} if key == "walk" else None,
        )
    yield test(
        data[former],
        -z.loc[former, "fev1pp_utah"],
        axes,
        "lower_FEV1",
        auc=False,
        cov=z.loc[former, base[:-1]].values,
    )
    if comparison.sum() != 95:
        raise ValueError("Former smoking controls")
    yield test(data[comparison], cases[comparison], axes, "COPD_vs_controls")


def density(g, folder, axes):
    for n in bd.TEST:
        data, m = read(g, folder, n)
        if n == 56814:
            for key, num in [("post", (26, 16)), ("pre", (16, 15))]:
                use = m.state.eq(key + "menopausal")
                y = m.loc[use, "bone mineral density"].eq("low BMD")
                if tuple(np.bincount(y.astype(int))) != num:
                    raise ValueError("Stratum change")
                yield test(data[use], y, axes, key)
        else:
            group = m.title.str.extract(r"(?i)(high|low) (?:BMD|PBM)")[0].str.lower()
            if group.isna().any():
                raise ValueError("Unexpected group")
            y = group.eq("low")
            if tuple(np.bincount(y.astype(int))) != {7158: (14, 12), 62402: (5, 5)}[n]:
                raise ValueError("Group counts")
            yield test(data, y, axes, "peak" if n == 7158 else "hip")


def persons(data, m):
    keep = m["disease state"].isin(["P-MCI", "S-MCI"])
    people = m.loc[keep].copy()
    people["y"] = people["disease state"].eq("P-MCI").astype(int)
    people["sex"] = people.Sex.map({"M": 1, "F": 0})
    people["age"] = pd.to_numeric(people.age.str.removesuffix("y"))
    people["id"] = people["subject id"]
    units = people.groupby("id")
    if (
        len(people) != 67
        or len(units) != 52
        or people.sex.isna().any()
        or not units[["y", "sex"]].nunique().eq(1).all().all()
    ):
        raise ValueError("Unresolved person")
    age = units.age.transform("min")
    chosen = people.age.eq(age) | age.isna()
    participants = units.agg(
        y=("y", "first"),
        age=("age", "min"),
        sex=("sex", "first"),
        visits=("id", "size"),
    )
    if participants.y.sum() != 22 or participants.age.isna().sum() != 1:
        raise ValueError("Unexpected progression")
    x = data.loc[people.index]
    first = x[chosen].groupby(people.id[chosen]).mean()
    all_visits = x.groupby(people.id).mean()
    if not participants.index.equals(first.index) or not participants.index.equals(
        all_visits.index
    ):
        raise ValueError("Visit order")
    return first, participants, all_visits


def matched(people):
    # Nearest age first within sex, breaking ties deterministically by study ID.
    pos = people.index[people.y == 1]
    neg = people.index[people.y == 0]
    candidates = sorted(
        (abs(people.age[i] - people.age[j]), i, j)
        for i in pos
        for j in neg
        if people.sex[i] == people.sex[j] and abs(people.age[i] - people.age[j]) <= 2
    )
    seen = set()
    pairs = []
    for d, i, j in candidates:
        if i in seen or j in seen:
            continue
        pairs.append((i, j))
        seen.update([i, j])
    return pairs


def brain(g, folder, axes):
    x, p, avg = persons(*read(g, folder, bd.EVAL))
    valid = p.age.notna()
    cov = p.loc[valid, ["age", "sex"]]
    yield test(x, p.y, axes, "progression")
    yield test(
        x[valid], p.y[valid], axes, "known_age", cov=cov, extra={"age": p.age[valid]}
    )
    yield test(avg, p.y, axes, "average_visits")
    one = p.visits.eq(1)
    yield test(x[one], p.y[one], axes, "single_visit")
    u, q, _ = persons(*read(g, folder, bd.EVAL, True))
    pd.testing.assert_frame_equal(p, q)
    yield test(u, p.y, axes, "TPM")
    pairs = matched(p.loc[valid])
    a, b = zip(*pairs, strict=True)
    delta = x.loc[list(a)].to_numpy() - x.loc[list(b)].to_numpy()
    score = delta @ ba.unit(axes.loc[x.columns].to_numpy().T).T
    wins = ((score > 0) + 0.5 * (score == 0)).mean(0)
    yield (
        pd.DataFrame(
            {
                "check": "paired_age_sex",
                "method": axes.columns,
                "metric": "fraction_pairs",
                "genes": x.shape[1],
                "n": 2 * len(pairs),
                "positive": len(pairs),
                "estimate": wins,
            }
        ),
        [],
    )


def validation(folder):
    records = []
    for n in bd.TRAIN:
        x, y, genes = bd.load_training(folder, n)
        for i, size, tr, te in bf.subsets(y, n):
            vectors, _ = ba.outputs(n, x, y, genes, i, size, tr, te)
            for key, v in vectors.items():
                score = x[te] @ ba.unit(v)
                records.append(
                    {
                        "train": n,
                        "fold": i,
                        "size": size,
                        "method": key,
                        "n_test": len(te),
                        "cases": int(y[te].sum()),
                        "auc": roc_auc_score(y[te], score),
                    }
                )
    return pd.DataFrame(records)


def description(g):
    rows = []
    for n in bd.TRAIN:
        m = bd.metadata(g, n)
        y = bd.training(n, m)
        for val in (0, 1):
            t = m.loc[y[y == val].index]
            info = {"series": n, "case": val, "n": len(t)}
            if S == "copd":
                info.update(
                    female=int(t.Sex.eq("F").sum()),
                    age=pd.to_numeric(t["age (years)"]).mean(),
                    pack_years=pd.to_numeric(t["pack years smoked"]).mean(),
                    batches=t["microarray batch"].nunique(),
                )
                for k in "234":
                    info["GOLD_" + k] = int(t["gold stage"].eq(k).sum())
            elif S == "alz":
                info.update(
                    female=int(t.gender.eq("Female").sum()),
                    age=pd.to_numeric(t.age).mean(),
                )
            else:
                info.update(
                    female=int(t.gender.eq("Female").sum()),
                    postmenopausal=int(t.state.eq("postmenopausal").sum()),
                )
            rows.append(info)
    return pd.DataFrame(rows)


def verdict(table, comparison):
    results = []
    t = table.set_index(["check", "method"])
    chance = 0 if S == "copd" else 0.5
    for n in bd.TRAIN:
        key = f"{n}_full_generated"
        primary = t.loc[(PRIMARY, key), :]
        repeat = all(
            t.loc[(PRIMARY, f"{n}_full_seed_{seed}"), "estimate"] > chance
            for seed in SEEDS
        )
        paired = comparison.loc[comparison.train == n, "low"].gt(0).all()
        ok = primary.low > chance and repeat
        if S == "alz":
            ok = ok and t.loc[("known_age", key), "adjusted"] > 0
        if S == "osteo":
            ok = ok and all(t.loc[(c, key), "estimate"] > 0.5 for c in ("peak", "hip"))
        results.append(
            {
                "train": n,
                "primary": primary.estimate,
                "lower": primary.low,
                "upper": primary.high,
                "both_seeds": repeat,
                "external": ok,
                "above_three": paired,
            }
        )
    result = pd.DataFrame(results)
    result["overall"] = result.external.all()
    result["added_value"] = result.overall & result.above_three.all()
    return result


def run(g, folder, check):
    bf.eligible()
    axes = ba.frozen()
    bs.publish(g, folder, True)
    more = bd.cd.read(bs.EX / "axes.csv.gz").set_index("gene", verify_integrity=True)
    if not axes.index.equals(more.index):
        raise ValueError("Different subset panel")
    axes = axes.join(more, validate="1:1")
    bd.publish("composition.csv", description(g), check)
    bd.publish("validation.csv", validation(folder), check)
    studies = {"copd": lung, "osteo": density, "alz": brain}
    results, paired = zip(*studies[S](g, folder, axes), strict=True)
    table = pd.concat(results, ignore_index=True)
    comparison = pd.DataFrame([q for group in paired for q in group])
    gates = verdict(table, comparison)
    bd.publish("outside.csv", table, check)
    bd.publish("paired.csv", comparison, check)
    bd.publish("transfer.csv", gates, check)
    print(gates.to_string(index=False))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("raw", type=Path)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.raw, a.folder, a.check)
