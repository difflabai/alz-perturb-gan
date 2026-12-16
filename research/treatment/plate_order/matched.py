"""Build comparison sets using only identities, scores and plate assignments."""

import csv
import gzip
import hashlib
import json
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "shared_tests"))
import eligibility as e

UNIT = ["key", "level"]
TENS = "10 µM"
LOW = "Lower"
ARCHIVE = "History"
NEW = ["ParticleGAN for pairs", "ParticleGAN for pairs repeat"]
LINE = e.FREEZE["target_line"]
LEVELS = ROOT / "levels"


def read(name, cols=None):
    f = ROOT / name
    return pd.read_csv(
        f,
        usecols=cols,
        keep_default_na=False,
        low_memory=False,
        float_precision="round_trip",
    )


def save(name, t, check):

    value = t.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    path = HERE / name
    if path.suffix == ".gz":
        if check:
            if gzip.decompress(path.read_bytes()) != value:
                raise ValueError("Drift " + str(name))
            return
        value = gzip.compress(value, mtime=0)
    e.store(path, value, check)


def order(p):
    return hashlib.sha256(("well-review-20261216|" + p).encode()).hexdigest(), p


def source():
    _, fam, _ = e.inputs()
    meta = json.loads((LEVELS / "freeze.json").read_text())
    if (
        meta["recipe"] != "unified_v17"
        or meta["release"] != e.FREEZE["release"]
        or meta["study"] != e.STUDY
    ):
        raise ValueError("Version mismatch")
    for src, h in meta["inputs"].items():
        if e.digest(LEVELS / src) != h:
            raise ValueError("Changed concentrations")
    u = read("repurpose/universe.csv")
    u["cluster"] = u.key.map(lambda k: fam[k]["family"])
    if not u.key.is_unique or any(
        fam[a.key]["inchikey"] != a.inchikey for a in u.itertuples()
    ):
        raise ValueError("Chemical identity")
    if set(u.cluster[u.role == "fit"]) & set(
        u.cluster[u.role.isin(["listed", "history"])]
    ):
        raise ValueError("Expanded family crosses split")
    return u


def inventory(u):
    # No expression or growth results enter this table.
    groups = []
    for standalone in [True, False]:
        cohort = u[u.role.isin(["listed"] if standalone else ["fit", "history"])]
        src = "quality" if standalone else "wider_plates"
        fields = ["key", "pert_id", "qc_pass", "pert_dose", "rna_plate", "rna_well"]
        w = read(src + "/wells.csv.gz", fields)
        w = w[(w.qc_pass == 1) & w.key.isin(cohort.key)].rename(
            columns={"pert_dose": "level"}
        )
        m = read(
            "available_peaks/material.csv"
            if standalone
            else "wider_plates/materials.csv.gz"
        )
        col = "expected" if standalone else "original"
        w = w.merge(
            m[["key", "pert_id", col, "decision"]],
            how="left",
            validate="m:1",
            on=["key", "pert_id"],
        )
        w = w.merge(cohort[["key", "inchikey"]], on="key", validate="m:1")
        if (
            (w[col] != w.inchikey).any()
            or (w.rna_plate == "").any()
            or (w.rna_well == "").any()
        ):
            raise ValueError("Unverified source")
        w["held"] = ~w.decision.isin(["consistent", "supported by earlier structure"])
        w["material_hold"] = w.groupby(UNIT).held.transform("max")
        groups.append(w[UNIT + ["rna_plate", "rna_well", "material_hold"]])
    result = pd.concat(groups, ignore_index=True).drop_duplicates()
    cur = read("plasma_review/current.csv", ["key", "free_peak_min_uM", "gap"])
    result = result.merge(cur, on="key", how="left", validate="m:1")
    result["limit"] = pd.to_numeric(
        result.free_peak_min_uM.replace("", np.nan), errors="raise"
    )
    result["covered"] = (result.level <= result.limit) & (result.limit > 0)
    result["held"] = result.material_hold | result.gap.eq("material")
    result = result[~result.held].copy()
    info = (
        result.groupby(UNIT)
        .agg(plates=("rna_plate", "nunique"), covered=("covered", "first"))
        .reset_index()
    )
    layout = (
        result.groupby(UNIT + ["rna_plate"])
        .rna_well.agg(lambda q: "|".join(sorted(set(q))))
        .reset_index()
    )
    return info, layout


def models(task, u):
    if task == TENS:
        train = read("repurpose/development.csv")
        test = read("repurpose/rankings.csv")
        train["level"] = 10.0
        test["level"] = 10.0
        cols = train.columns[1:17].tolist()
        methods = test.columns[4:-1].tolist()
        if not np.array_equal(test.columns[4:20], cols):
            raise ValueError("10 inputs")
    elif task == LOW:
        train = read("levels/development.csv.gz")
        test = read("levels/predictions.csv.gz")
        test = test[test.role == "listed"].copy()
        cols = train.columns[3:19].tolist()
        methods = test.columns[6:].tolist()
        if not np.array_equal(test.columns[6:22], cols):
            raise ValueError("Lower inputs")
        f = read("levels/inputs.csv.gz", ["key", "level", "family", "role"])
        f = f[f.role == "fit"].reset_index(drop=True)
        pd.testing.assert_frame_equal(train[UNIT], f[UNIT], check_exact=True)
        train["fold"] = -1
        for i, (_, ix) in enumerate(GroupKFold(5).split(f, groups=f.family)):
            train.loc[ix, "fold"] = i
    else:
        raise ValueError(task)
    tr = train[UNIT + ["fold"] + cols].copy()
    te = test[UNIT + methods].copy()
    if not set(train.key) <= set(u[u.role == "fit"].key) or set(test.key) & set(
        train.key
    ):
        raise ValueError("Wrong roles")
    if not test.family.equals(
        test.key.map(u.set_index("key").family)
    ) or not test.role.equals(test.key.map(u.set_index("key").role)):
        raise ValueError("Wrong original families")
    if (
        len(methods) != len(set(methods))
        or len(cols) != 16
        or test.duplicated(UNIT).any()
        or train.duplicated(UNIT).any()
    ):
        raise ValueError("Scores")
    return tr, te, cols, methods


def tables(task, u, inv):
    tr, te, cols, methods = models(task, u)
    data = []
    for raw in [tr, te]:
        z = raw.copy()
        z = z.merge(u[["key", "name", "role", "cluster"]], on="key", validate="m:1")
        if raw is te:
            if set(z.role) - {"listed", "history"}:
                raise ValueError("Reserved roles")
            z["fold"] = -1
        elif set(z.role) != {"fit"} or z.groupby("cluster").fold.nunique().max() != 1:
            raise ValueError("Training crosses folds")
        if not np.isfinite(
            z[cols if raw is tr else methods].astype(float).to_numpy()
        ).all():
            raise ValueError("Non-finite predictions")
        z = z.merge(inv, on=UNIT, validate="1:1")
        z = z[z.plates >= 2].sort_values(UNIT).reset_index(drop=True)
        if raw is te and task == TENS:
            prev = read("shared_tests/eligible.csv", ["key", "10 µM"])
            if set(z[z.role == "listed"].key) != set(prev[prev["10 µM"] != ""].key):
                raise ValueError("Changed 10 µM pool")
        data.append(z)
    return *data, cols, methods


def common(t, layout):
    # One undirected edge per two compounds at one concentration.
    if t.duplicated(UNIT).any() or not np.array_equal(t.index, np.arange(len(t))):
        raise ValueError("Row identity")
    loc = t[UNIT + ["fold"]].assign(idx=t.index)
    link = layout.merge(loc, on=UNIT, validate="m:1")
    if not np.array_equal(link.groupby("idx").size().to_numpy(), t.plates):
        raise ValueError("Missing plates")
    clusters = t.cluster.to_numpy()
    edges = defaultdict(list)
    for (_, _, p), ix in link.groupby(["level", "fold", "rna_plate"]).idx:
        for i, j in combinations(sorted(ix), 2):
            if clusters[i] != clusters[j]:
                edges[i, j].append(p)
    return {
        k: tuple(sorted(v, key=order)) for k, v in sorted(edges.items()) if len(v) >= 2
    }


def level_weights(t, ix):
    # Each drug has mass 1/N. Within it, give each level equal mass, then each partner.
    a = np.asarray(ix, dtype=int).reshape(-1, 2)
    if not len(a):
        raise ValueError("No shared plates")
    n = np.bincount(a.ravel(), minlength=len(t))
    keys = np.unique(t.key, return_inverse=True)[1]
    counts = np.bincount(keys, weights=n > 0)
    mass = 1 / (n[a] * counts[keys[a]] * np.count_nonzero(counts))
    if not np.isclose(mass.sum(), 1):
        raise ValueError("Incorrect weights")
    return a, mass


def load_plates(development):
    # Do not parse test response columns during training.
    u = source()
    roles = ["fit"] if development else ["listed", "history"]
    keep = set(u[u.role.isin(roles)].key)
    out = {}
    for prefix in (
        ["wider_plates"] if development else ["wider_plates", "individual_wells"]
    ):
        cols = ["key", "pert_dose", "rna_plate", "direct", "rank"]
        with gzip.open(
            ROOT / prefix / "plates.csv.gz", "rt", encoding="utf-8", newline=""
        ) as f:
            rows = [
                {c: r[c] for c in cols} for r in csv.DictReader(f) if r["key"] in keep
            ]
        for row in rows:
            k = row["key"]
            if k not in keep:
                continue
            name = k, e.number(row["pert_dose"]), row["rna_plate"]
            if name in out or order(name[2])[0] != row["rank"]:
                raise ValueError("Plate mismatch")
            out[name] = e.number(row["direct"])
    return out


def margins(t, ix, groups, plates):
    which = list(t[UNIT].itertuples(index=False, name=None))

    def pair(a, b, pp):
        d = [plates[*which[a], p] - plates[*which[b], p] for p in pp]
        return d[0], sum(d[1:]) / (len(d) - 1)

    y = np.array([pair(i, j, p) for (i, j), p in zip(ix, groups, strict=True)])
    if not np.isfinite(y).all():
        raise ValueError("Missing margin")
    return y


def round_dir(task):
    return ROOT.parent / (
        "rounds/2026-12-16-order-"
        + {TENS: "ten", LOW: "lower", ARCHIVE: "history"}[task]
    )
