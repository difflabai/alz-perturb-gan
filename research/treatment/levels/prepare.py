"""Build the lower-level input table. No listed lower response enters the model."""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from extract import HERE, LINES

from measurements import load_panel, opposition  # isort: skip

META = "9591684efa97bc8dad99a5cb29b70151a055571e7e2bfffb141acb15b83c53dd"
VALUES = "bd60baa628df07f9acadc277431250d7a290c5607723c4bfdf6344e2a87fb648"
LEVELS = "1c0c973f4b7d9c38616de0abc97743b60171aa057876a23a4943ae02b655c1ed"
OLD = HERE.parent / "repurpose"
COVER = HERE.parent / "coverage"


def packed(t):
    return gzip.compress(
        t.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode(),
        mtime=0,
    )


def other_cells(cache, u):
    if (
        hashlib.sha256(
            gzip.decompress((cache / "sigmeta.csv.gz").read_bytes())
        ).hexdigest()
        != META
    ):
        raise ValueError("LINCS metadata changed")
    meta = pd.read_csv(cache / "sigmeta.csv.gz", low_memory=False)
    axis = pd.read_csv(
        HERE.parent / "mechanisms/direction.csv",
        float_precision="round_trip",
        keep_default_na=False,
        na_values={"direct": [""]},
    )
    m = meta.set_index("sig_id")
    with np.load(cache / "others.npz") as z:
        ids = z["ids"]
        v = z["values"]
        if hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest() != VALUES:
            raise ValueError("Different independent profiles")
        np.testing.assert_array_equal(z["genes"], axis.gene)
    m = m.loc[ids].reset_index()
    if not (m.cell_iname.isin(LINES) & m.pert_time.eq(24) & m.qc_pass.gt(0)).all():
        raise ValueError("Invalid source")
    m["key"] = m.key.map(u.set_index("inchikey").key)
    chosen = m.key.notna()
    groups = m.loc[chosen, ["key", "cell_iname", "pert_dose"]].reset_index(drop=True)
    y = pd.DataFrame(v[chosen.to_numpy()].astype(float))
    if not np.isfinite(y.to_numpy()).all():
        raise ValueError("Incomplete source signature")
    agg = y.groupby([groups[c] for c in groups]).mean()
    return pd.Series(
        opposition(agg.to_numpy(), axis.direct.to_numpy(float)),
        index=agg.index,
        name="score",
    ).reset_index()


def targets(reach, u, study):
    path = reach / "levels.csv.gz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != LEVELS:
        raise ValueError("Archived measurements changed")
    known = set(u.key[u.role == "fit"])
    eligible = set(u.key[u.role.isin(["fit", "listed"])])
    pairs = {}
    high = {}
    with gzip.open(path, "rt") as f:
        for r in csv.DictReader(f):
            if r["study"] != study or r["key"] not in eligible:
                continue
            key = r["key"]
            dose = float(r["pert_dose"])
            if dose == 10:
                high[key] = float(r["score"])
            elif 0.01 <= dose <= 5:
                # Test levels are known by design. Their responses are masked.
                pairs[key, dose] = float(r["score"]) if key in known else None
    if set(high) != eligible:
        raise ValueError("Missing high measurements")
    return pairs, high


def nearest(rows, x):
    if not rows:
        return None
    d, y = min(rows, key=lambda z: (max(z[0] / x, x / z[0]), z[0]))
    return y if max(d / x, x / d) <= 1.25 else None


def build(reach, cache):
    meta = json.loads((OLD / "freeze.json").read_text())
    u = load_panel(OLD)
    observed, high = targets(reach, u, meta["study"])
    others = other_cells(cache, u)
    source = {
        (k, line): list(zip(a.pert_dose, a.score))
        for (k, line), a in others.groupby(["key", "cell_iname"])
    }
    quotes = others.groupby("key").pert_dose.unique().to_dict()
    current = pd.read_csv(COVER / "current.csv", keep_default_na=False).set_index("key")
    audit = pd.read_csv(COVER / "audit.csv").set_index("key")
    peaks = audit.original_peak.fillna(audit.second_peak)

    def support(key, d):
        return {line: nearest(source.get((key, line)), d) for line in LINES}

    # Additional unmeasured levels are hypotheses only. Require support from
    # two different non-target lines at each level and a documented peak.
    queries = set()
    for k in sorted(current.index[current.result == "Too little data"]):
        peak = peaks[k]
        if not np.isfinite(peak):
            continue
        options = sorted(
            [
                x
                for x in quotes.get(k, [])
                if 0.01 <= x <= 5
                and x <= peak
                and sum(y is not None for y in support(k, x).values()) >= 2
            ],
            reverse=True,
        )
        if not options:
            continue
        upper = options[0]
        lower = next((x for x in options if x <= upper / 2), None)
        if lower and (k, upper) not in observed and (k, lower) not in observed:
            queries.update([(k, upper), (k, lower)])
    output = []
    panel = u.set_index("key")
    for key, x in sorted(set(observed) | queries):
        r = panel.loc[key]
        out = {
            "key": key,
            "name": r["name"],
            "role": "query" if (key, x) in queries else r.role,
            "family": r.family,
            "level": x,
            "main": high[key],
            "train_y": observed.get((key, x)),
            "peak": peaks.get(key),
        }
        out.update(support(key, x))
        out.update({k + "_main": v for k, v in support(key, 10).items()})
        output.append(out)
    table = pd.DataFrame(output)
    if not table.train_y.notna().equals(table.role.eq("fit")):
        raise ValueError("Incorrect mask")
    return table


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("reach", type=Path)
    p.add_argument("cache", type=Path)
    args = p.parse_args()
    table = build(args.reach, args.cache)
    (HERE / "inputs.csv.gz").write_bytes(packed(table))
    print(table.groupby("role").key.agg(["nunique", "size"]))
