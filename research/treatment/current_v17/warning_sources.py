"""Extend image coverage by full recorded parent key before reading the outcome table."""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import gzip
import hashlib


def stamp(f):
    with f.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def read(f):
    return pd.read_csv(f, keep_default_na=False, float_precision="round_trip")


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
WIDE = ROOT / "wider_tests"
D = json.loads((ROOT / "repurpose" / "freeze.json").read_text())["study"]

LUNG = Path(os.getenv("LUNG", ROOT.parents[1])) / "research/treatment"
sys.path.insert(0, str(ROOT / "image_counts"))
sys.path.insert(0, str(LUNG / "morphology"))
import extract_counts as a549
import profiles as jump

OUT = HERE / "warnings"
IN = OUT / "inputs"
SPLITS = 4
SCREEN = {"copd": (691, 35), "osteo": (79, 13), "alz": (1516, 172)}


def save(p, t, check):
    f = OUT / p
    if isinstance(t, pd.DataFrame):
        b = t.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    else:
        b = (json.dumps(t, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if f.suffix == ".gz":
        b = gzip.compress(b, mtime=0)
    if check:
        if f.read_bytes() != b:
            raise ValueError(f"Changed output {p}")
    else:
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_bytes(b)


def table(p):
    return pd.read_csv(
        OUT / p, float_precision="round_trip", keep_default_na=False, na_values=[""]
    )


def roster():
    t = read(WIDE / "compounds.csv")
    y = t[t.test][["key", "name", "family", "um", "listing", "listed"]].reset_index(
        drop=True
    )
    if (
        not y.key.is_unique
        or not y.key.is_monotonic_increasing
        or len(y) != SCREEN[D][0]
    ):
        raise ValueError("Wrong test set")
    rank = read(WIDE / "groups.csv").set_index("family").position
    if set(t.family) != set(rank.index) or not rank.is_unique:
        raise ValueError("Changed split order")
    y["order"] = y.family.map(rank)
    sizes = y.groupby(["family", "order"]).size().reset_index(name="size")
    load = np.zeros(SPLITS, int)
    folds = {}
    for v in sizes.sort_values(["size", "order"], ascending=[False, True]).itertuples():
        j = load.argmin()
        folds[v.family] = int(j)
        load[j] += v.size
    y["fold"] = y.family.map(folds)
    a = read(WIDE / "identity.csv").set_index("key")
    y["identity"] = y.key.map(a.status)
    y["strict"] = y.key.map(a.strict)
    r = read(WIDE / "amounts.csv").query('pool=="near"').set_index("key")
    y["rna"] = y.key.isin(r.index)
    y["lines"] = y.key.map(r.lines).fillna(0).astype(int)
    if y.groupby("fold").family.nunique().min() < 2:
        raise ValueError("No family comparison")
    if y.isna().any().any() or len(set(folds.values())) != SPLITS or (load == 0).any():
        raise ValueError("Unassigned group")
    return y


def mapping(y, folder):
    for f in ["compound.csv.gz", "perturbation_control.csv"]:
        jump.verify(folder, f)
    ctrl = read(folder / "perturbation_control.csv")
    inventory = read(folder / "compound.csv.gz")
    if ctrl[ctrl.Metadata_Name == "DMSO"].Metadata_JCP2022.tolist() != [jump.DMSO]:
        raise ValueError("Missing solvent")
    t = inventory.rename(
        columns={"Metadata_JCP2022": "jump", "Metadata_InChIKey": "key"}
    )
    t = t[t.key.str.fullmatch("[A-Z]{14}-[A-Z]{10}-[A-Z]")].copy()
    if not t.jump.is_unique:
        raise ValueError("Duplicate sample code")
    # Exclude ambiguous keys before removing controls, even if only one copy is not a control.
    ok = ~t.jump.isin(ctrl.Metadata_JCP2022)
    link = t[ok & ~t.key.duplicated(False)].set_index("key").jump
    c = y.key.str[:14]
    x = t[ok & ~t.key.str[:14].duplicated(False)]
    extra = c.map(dict(zip(x.key.str[:14], x.key, strict=True))).mask(
        c.duplicated(False)
    )
    q = y[["key"]].copy()
    q["jump"] = q.key.map(link)
    q["connectivity_only"] = extra.where(q.jump.isna())
    if not q.jump.dropna().is_unique:
        raise ValueError("Multiple parent lookup")
    return q


def images(y, folder, check):
    q = mapping(y, folder)
    data, names = jump.read(folder, set(q.jump.dropna()))
    info, values, wells = jump.transform(data, names)
    for name, t in [("jump.csv.gz", values), ("jump_wells.csv.gz", wells)]:
        save(IN / name, t, check)
    return q.merge(info, on="jump", how="left", validate="m:1")


def counts(y, check):
    if stamp(a549.DATA / "archive.tar.gz") != a549.ARCHIVE:
        raise ValueError("Changed A549 source")
    _, a = a549.layout()
    v = {k: t for k, t in a549.records().groupby("broad_id")}
    l = y.set_index("key", drop=False)[["key", "name", "family"]].assign(role="test")
    records = []
    for sample, r in a.groupby("sample_id"):
        if sample not in a549.SPECIAL:
            info = a549.material(r, v.get(sample), l)
            if "key" in info:
                records.append(dict(sample_id=sample, layout=r.layout.iloc[0], **info))
    candidates = pd.DataFrame(records)
    hit = candidates.decision.eq("include")
    candidates["use"] = hit & ~candidates.key.where(hit).duplicated(False)
    q = candidates[candidates.use]
    if not q.key.is_unique or not q.sample_id.is_unique:
        raise ValueError("Multiple A549 matches")
    save(IN / "stocks.csv", candidates, check)
    wells, ctrl = a549.observed(q)
    a549.save("controls.csv.gz", ctrl, True)
    if wells.duplicated(["plate", "key", "step"]).any():
        raise ValueError("Reused plate")
    agg = a549.summarize(wells)
    save(IN / "counts.csv.gz", agg, check)
    save(IN / "wells.csv.gz", wells, check)
    z = q[["key", "sample_id"]].copy()
    for name, step in [("low", 1), ("high", 0)]:
        b = agg[agg.step.eq(step)].set_index("key")
        z["n_" + name] = z.key.map(b.n).fillna(0).astype(int)
        z[name] = z.key.map(b.ratio.where(b.n >= 2))
    return z


def receipt():
    raw = [
        HERE / "WARNING_PLAN.md",
        HERE / "warning_sources.py",
        WIDE / "compounds.csv",
        WIDE / "groups.csv",
        WIDE / "identity.csv",
        WIDE / "amounts.csv",
        WIDE / "vectors.csv.gz",
        (HERE / "context") / "inference.json",
        ROOT / "image_counts/plates.csv",
        ROOT / "image_counts/controls.csv.gz",
        ROOT / "image_counts/image_common.py",
        ROOT / "image_counts/extract_counts.py",
    ]
    return dict(
        study=D,
        jump=jump.HASHES,
        archive=a549.ARCHIVE,
        extract=stamp(Path(jump.__file__)),
        files={
            str(f.relative_to(ROOT)): stamp(f)
            for f in raw + [p for p in sorted(IN.glob("*.csv*")) if p.is_file()]
        },
    )


def frozen():
    if json.loads((OUT / "inputs.json").read_text()) != receipt():
        raise ValueError("Sources changed")
    t = table(IN / "coverage.csv")
    pd.testing.assert_frame_equal(t[roster().columns], roster())
    return t


def run(folder, check):
    if not __debug__:
        raise ValueError("Source validation requires Python assertions enabled")
    y = roster()
    extra = images(y, folder, check)
    w = counts(y, check)
    t = y.merge(extra, on="key", validate="1:1").merge(
        w, on="key", how="left", validate="1:1"
    )
    t["image"] = t.length.notna()
    t["count"] = t[["low", "high"]].notna().all(axis=1)
    save(IN / "coverage.csv", t, check)
    save("inputs.json", receipt(), check)
    z = frozen()
    print(
        D,
        len(z),
        z.groupby("fold").size().tolist(),
        z[["rna", "image", "count"]].sum().to_dict(),
        len(z.dropna(subset=["connectivity_only"])),
        "additional connectivity links",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    run(a.folder, a.check)
