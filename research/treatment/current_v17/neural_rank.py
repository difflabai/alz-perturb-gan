"""Forecast the lab's viability warning without using outcomes from any query family."""

import argparse
import hashlib
import json
from math import ceil
from pathlib import Path

import numpy as np
import pandas as pd

import neural_context as nc
from context_data import HERE, ROOT, publish, read, stamp
from neural_context import LAB, NQ, chemistry

# The context module places the registered drug study before the donor code.
if nc.LAB != ROOT / "neural":
    raise ValueError("Wrong registry")
from roster import kernels

ROUND = ROOT.parent / "rounds/2026-12-20-neural-counts"
HIGH = "10 µM"
MAIN = "ParticleGAN · 10 µM"
COMPS = (
    "Chemistry",
    "Three neighbors",
    "Prefix · 10 µM",
    "Measured · 10 µM",
    "Projected · 10 µM",
)
AUX = ("Counts · 1 µM", "Counts · 10 µM", "Lost RNA wells")
SELECTIONS = ("First plate", "Last plate")
FRACTIONS = (0.25, 0.5, 1.0)
ALPHABET = {
    "reference": "Reference",
    "direct": "Measured",
    "projected": "Projected",
    "generated": "ParticleGAN",
}


def raw_counts():
    # Keep all linked wells, including low totals.
    x = pd.read_csv(
        LAB / "coverage.csv", keep_default_na=False, float_precision="round_trip"
    )
    x = x[x.gsm.ne("")].copy()
    if (
        len(x) != 764
        or not x.well.is_unique
        or not x.gsm.is_unique
        or x.total.min() <= 0
    ):
        raise ValueError("Bad RNA metadata")
    if ((x.total >= 30000) != x.reason.eq("retained")).any():
        raise ValueError("Changed cutoff")
    x["level_uM"] = pd.to_numeric(x.level_uM, errors="coerce")
    base = read(LAB / "reagents.csv")
    out = []
    for row in base.itertuples():
        pl = x[x.plate.eq(row.plate)]
        ref = pl[pl.drug.eq("dmso")].total
        t = pl[pl.id.eq(row.id)]
        if len(ref) < 6 or set(t.drug) != {row.drug}:
            raise ValueError("No matched vehicle or wrong name")
        rec = {
            "plate": row.plate,
            "id": row.id,
            "name": row.drug,
            "key": row.inchikey,
            "identity": row.identity,
            "ref_n": len(ref),
            "ref_median": ref.median(),
        }
        for level in nc.DOSES:
            a = t[t.level_uM.eq(level)].total
            rec.update(
                {
                    f"n_{level}": len(a),
                    f"retained_{level}": int((a >= 30000).sum()),
                    f"median_{level}": a.median(),
                    f"ratio_{level}": a.median() / ref.median(),
                }
            )
        out.append(rec)
    t = pd.DataFrame(out).sort_values(["plate", "id"])
    if (
        len(t) != 85
        or t.id.nunique() != 80
        or t.duplicated(["plate", "id"]).any()
        or t.n_10.min() < 1
    ):
        raise ValueError("Missing raw measurements")
    return t


def microscopy(file, t):
    if stamp(file) != nc.enroll.FILES["source4.xlsx"]:
        raise ValueError("Study digest mismatch")
    a = pd.read_excel(file, usecols=["Plate", "LINCSID", "Drug", "IsToxic"]).rename(
        columns={
            "Plate": "plate",
            "LINCSID": "id",
            "Drug": "name",
            "IsToxic": "warning",
        }
    )
    if len(a) != len(t) or not a.warning.isin([0, 1]).all() or a.warning.sum() != 17:
        raise ValueError("Study labels changed")
    join = t.merge(
        a, on=["plate", "id", "name"], validate="1:1", how="left", indicator=True
    )
    if not join.pop("_merge").eq("both").all():
        raise ValueError("Missing label")
    return join


def pick(t, which):
    if which not in SELECTIONS:
        raise ValueError("Wrong policy")
    v = t.sort_values(["plate", "id"]).drop_duplicates(
        "id", keep="first" if which == SELECTIONS[0] else "last"
    )
    if v.id.nunique() != 80:
        raise ValueError("Reagent collapsed incorrectly")
    return v.sort_values(["key", "id"]).reset_index(drop=True)


def embeddings(t, bits):
    # Dose, state, blank or compound, position, feature.
    u = nc.cf.unpack(bits).astype(float).reshape(2, 4, len(t) + 1, 2, nc.cf.WIDTH)
    cell = u[:, :, :, 1]
    response = cell[:, :, 1:] - cell[:, :, :1]
    values = {"Prefix": u[:, 0, 1:, 0]}
    for i, k in enumerate(nc.cd.CONTEXTS):
        a = response[:, i]
        values[ALPHABET[k]] = a - response[:, 0] if i else a
    features = {}
    for method, y in values.items():
        for label, z in (("1 µM", y[0]), (HIGH, y[1]), ("Change", y[1] - y[0])):
            if not np.isfinite(z).all() or np.min(np.linalg.norm(z, axis=1)) < 1e-12:
                raise ValueError("Flat vectors")
            features[f"{method} · {label}"] = kernels.cosine(z)
    return features


def partitions(families, frac):
    if frac not in FRACTIONS:
        raise ValueError("Unregistered budget")
    ordered = sorted(
        set(families),
        key=lambda g: hashlib.sha256(("20122026|" + g).encode()).hexdigest(),
    )
    if len(ordered) < 5:
        raise ValueError("Too few families")
    count = ceil(frac * (len(ordered) - 1))
    for group in ordered:
        eligible = [g for g in ordered if g != group][:count]
        train = np.flatnonzero(np.isin(families, eligible))
        test = np.flatnonzero(families == group)
        if set(families[train]) & set(families[test]) or not len(test):
            raise ValueError("Family overlap")
        yield train, test


def predict(chem, features, families, plate, labels, frac):
    k = {"Chemistry": chem, **{key: (chem + a) / 2 for key, a in features.items()}}
    estimators = ["Three neighbors", "Plate", *k]
    pred = pd.DataFrame(np.nan, index=np.arange(len(chem)), columns=estimators)
    details = []
    for train, test in partitions(families, frac):
        y = labels[train]
        if not np.isin(y, [0, 1]).all():
            raise ValueError("Missing study outcome")
        for i in test:
            details.append(
                {
                    "index": i,
                    "fit": len(train),
                    "families": len(set(families[train])),
                    "constant": bool(y.max() == y.min()),
                }
            )
        if y.max() == y.min():
            pred.loc[test, :] = y[0]
            continue
        for i in test:
            local = y[plate[train] == plate[i]]
            pred.at[i, "Plate"] = local.mean() if len(local) else y.mean()
        pred.loc[test, "Three neighbors"] = (
            kernels.neighbors(chem[np.ix_(test, train)]) @ y
        )
        for column, cov in k.items():
            pred.loc[test, column] = (
                kernels.ridge(cov[np.ix_(train, train)], cov[np.ix_(test, train)]) @ y
            )
    if not np.isfinite(pred).all().all() or len(details) != len(pred):
        raise ValueError("Missing forecasts")
    return pred, pd.DataFrame(details).set_index("index").sort_index()


def after(v):
    if (
        v[["ratio_1", "ratio_10"]].isna().any().any()
        or v[["ratio_1", "ratio_10"]].min().min() <= 0
    ):
        raise ValueError("Cannot compare missing counts")
    return pd.DataFrame(
        {
            AUX[0]: -np.log(v.ratio_1),
            AUX[1]: -np.log(v.ratio_10),
            AUX[2]: v.retained_10.lt(3).astype(float),
        }
    )


def ranking(t, pred, meta, which, fraction):
    desc = t[["name", "key", "family", "id", "plate"]].copy()
    desc["display"] = desc.name + " (" + desc.key + ")"
    out = []
    for rule in pred:
        a = desc.assign(rule=rule, policy=which, fraction=fraction, score=pred[rule])
        if rule not in AUX:
            a = a.join(meta)
        a = a.sort_values(["score", "key"], ascending=[False, True]).reset_index(
            drop=True
        )
        a["rank"] = a.index + 1
        out.append(a)
    return pd.concat(out, ignore_index=True)


def forecast(t, z, x):
    chem, fam = chemistry(t)
    np.testing.assert_array_equal(t.family.to_numpy(), fam)
    features = embeddings(t, z)
    tables = []
    for which in SELECTIONS:
        data = pick(x, which)
        v = data[data.key.ne("")].reset_index(drop=True)
        for key in ["name", "key", "id"]:
            np.testing.assert_array_equal(v[key], t[key])
        v["family"] = fam
        for frac in FRACTIONS:
            pred, m = predict(
                chem, features, fam, v.plate.to_numpy(), v.warning.to_numpy(), frac
            )
            if frac == 1:
                pred = pred.join(after(v))
            tables.append(ranking(v, pred, m, which, frac))
    return pd.concat(tables, ignore_index=True)


def lists(q):
    data = q[q.fraction.eq(1) & q.policy.eq(SELECTIONS[0])]
    picks = {}
    for rule, x in data.groupby("rule"):
        if (
            len(x) != 77
            or not x.key.is_unique
            or x.family.nunique() != 68
            or not np.array_equal(x["rank"], np.arange(1, 78))
        ):
            raise ValueError("Bad prediction frame")
        picks[rule] = x.display.iloc[:5].tolist()
    if len(picks) != 21 or not {MAIN, *COMPS, *AUX}.issubset(picks):
        raise ValueError("Missing ranking")
    return picks


def lock():
    files = [
        HERE / "NEURAL_PLAN.md",
        HERE / "neural_rank.py",
        NQ / "model.json",
        LAB / "coverage.csv",
        NQ / "predictions.csv.gz",
        NQ / "rna.csv",
        ROUND / "round.json",
        ROUND / "picks.json",
    ]
    return {
        "model_inputs": "e20b2f99bc51f704bd6abb60610ddd8a8304ac30",
        "digests": {str(f.relative_to(ROOT.parent)): stamp(f) for f in files},
    }


def frozen():
    nc.load()
    q = read(NQ / "predictions.csv.gz")
    if json.loads((NQ / "lock.json").read_text()) != lock() or lists(q) != json.loads(
        (ROUND / "picks.json").read_text()
    ):
        raise ValueError("Changed forecasts")
    return q


def run(source, check):
    t, z = nc.load()
    x = raw_counts()
    report = forecast(t, z, microscopy(source, x))
    picks = lists(report)
    publish(NQ / "rna.csv", x, check)
    publish(NQ / "predictions.csv.gz", report, check)
    publish(
        ROUND / "round.json",
        {
            "title": "Alzheimer’s · flag a lower viable cell count",
            "endpoint": "Warning from microscopy at 10 µM after 48 hours.",
            "design": "Retrospective. A hit means a warning. Five slots among 77 neural cell tests. Related molecules were excluded from each fit. The counts and lost wells rules also use measurements after exposure.",
            "source": "research/treatment/current_v17/NEURAL_PLAN.md",
        },
        check,
    )
    publish(ROUND / "picks.json", picks, check)
    publish(NQ / "lock.json", lock(), check)
    frozen()
    print("Saved", len(report), "predictions across", len(picks), "rankings")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.source, a.check)
