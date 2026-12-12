"""Check an externally measured stimulation response against archived forecasts."""

import argparse
import csv
import gzip
import hashlib
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FIX = {
    "GSE193191_Gene_Counts_matrix_all_samples.csv.gz": "89f769af34d66d0f90b5ff0b58dd1bb9b1833f586871d84abda362254836faff",
    "GSE193191_series_matrix.txt.gz": "c3ac44bd62123d25203bfe0363cebf792af3fbd3985eeddd07a2226627e22754",
    "../hgnc_complete_set.txt": "806c55f9a3527fe220c9d99846677181534529f1231c76e97c015eaa51b96eed",
}
ACTIVITY = ("FOS", "JUN", "EGR1", "ARC", "NPAS4", "BDNF")
A = "CHEMBL52606"
B = "CHEMBL63"
MAIN = "Linked with ParticleGAN"
OBS = "Linked with measured state"
FP = "Fingerprint"
POS = "Activity genes"
OBSERVED = "Observed"
MIX = "forskolin + rolipram"
REF = ("direct", "separate", "conditional", "empirical")
PANEL = ("full", "without activity")
GROUPS = list(combinations(range(6), 3))
if GROUPS[-1] != (3, 4, 5):
    raise ValueError("Allocation order")


def save(name, frame, write):
    raw = frame.to_csv(index=False, lineterminator="\n", float_format="%.17g").encode()
    dest = HERE / name
    if write:
        dest.write_bytes(raw if dest.suffix != ".gz" else gzip.compress(raw, mtime=0))
    got = dest.read_bytes()
    if (gzip.decompress(got) if dest.suffix == ".gz" else got) != raw:
        raise ValueError("Changed " + name)


def resolve(ids, hgnc):
    if len(ids) == 0:
        raise ValueError("No genes")
    keys = pd.Series(ids, dtype=str)
    mapper = hgnc[hgnc.status.eq("Approved")]
    if keys.str.startswith("ENSG").mean() > 0.5:
        col = "ensembl_gene_id"
        keys = keys.str.split(".", regex=False).str[0]
    elif keys.str.fullmatch("[0-9]+").mean() > 0.5:
        col = "entrez_id"
    else:
        col = "symbol"
    m = mapper[mapper[col].ne("") & ~mapper[col].duplicated(False)].set_index(
        col, drop=False
    )
    symbols = keys.map(m.symbol)
    if symbols.notna().sum() < len(ids) * 0.5:
        raise ValueError("Check the ID system")
    return col, symbols


def read(data):
    for f, r in FIX.items():
        if hashlib.sha256((data / f).read_bytes()).hexdigest() != r:
            raise ValueError("Source checksum " + f)
    matrix, meta, ref = list(FIX)
    with gzip.open(data / meta, "rt") as h:
        info = {
            r[0]: r[1:]
            for r in csv.reader(h, delimiter="\t")
            if r and r[0] in ("!Sample_title", "!Sample_geo_accession")
        }
    titles = info["!Sample_title"]
    if len(titles) != 9 or len(set(titles)) != 9:
        raise ValueError("Samples")
    for i, t in enumerate(titles):
        tag = (
            ("1" if i < 3 else "2") + "ABC"[i % 3] + (" control" if i < 6 else " cLTP")
        )
        if tag not in t:
            raise ValueError("Bad treatment or time")
    raw = pd.read_csv(data / matrix, keep_default_na=False, dtype=str)
    if list(raw.columns[1:]) != titles:
        raise ValueError("Library order")
    x = raw.iloc[:, 1:].to_numpy(float)
    if not np.isfinite(x).all() or x.min() < 0 or x.sum(0).min() <= 0:
        raise ValueError("Counts")
    hgnc = pd.read_csv(data / ref, sep="\t", dtype=str, keep_default_na=False)
    col, symbols = resolve(raw.iloc[:, 0], hgnc)
    converted = np.log2(1 + x * 1e6 / x.sum(0))
    z = pd.DataFrame(converted[:, 3:], index=symbols).groupby(level=0, sort=True).mean()
    lib = pd.DataFrame(
        {
            "sample": info["!Sample_geo_accession"],
            "title": titles,
            "included": np.arange(9) >= 3,
            "total": x.sum(0),
            "non_integer": (x != np.round(x)).sum(0),
            "id": col,
            "original": len(x),
            "mapped": symbols.notna().sum(),
            "distinct": len(z),
        }
    )
    return lib, z


def unit(a):
    v = np.asarray(a, dtype=float)
    v = v - v.mean(axis=-1, keepdims=True)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    return np.divide(v, norm, out=np.zeros_like(v), where=norm > 1e-12)


def measured(z):
    if z.ndim != 2 or z.shape[1] != 6 or not np.isfinite(z).all():
        raise ValueError("Six cultures required")
    other = np.ones((20, 6)) * -1 / 3
    for j, g in enumerate(GROUPS):
        other[j, list(g)] = 1 / 3
    # Preserve exact zeros for direction checks.
    allocated = np.stack(
        [
            z[:, list(g)].mean(1) - z[:, np.flatnonzero(w < 0)].mean(1)
            for g, w in zip(GROUPS, other, strict=True)
        ]
    )
    pair = (z[:, 3:] - z[:, :3]).T
    drop = np.stack([np.delete(pair, i, axis=0).mean(0) for i in range(3)])
    np.testing.assert_allclose(allocated[-1], pair.mean(0), atol=1e-12)
    return allocated, pair, drop


def predictions(file):
    p = pd.read_csv(
        file, keep_default_na=False, float_precision="round_trip"
    ).set_index("gene", verify_integrity=True)
    cols = pd.MultiIndex.from_tuples(
        [tuple(k.split("|")) for k in p.columns],
        names=["method", "size", "key", "mode"],
    )
    if len(p) != 978 or not cols.is_unique or not np.isfinite(p.to_numpy()).all():
        raise ValueError("Forecast panel")
    p.columns = cols
    names = pd.read_csv(HERE / "compounds.csv").set_index("key").name.to_dict()
    methods = set(cols.get_level_values("method")) - {OBSERVED}
    if (
        len(methods) != 12
        or not {A, B} <= set(names)
        or len(names) != 6
        or len(cols) != 456
    ):
        raise ValueError("Methods")
    check = pd.read_csv(HERE / "hashes.csv").set_index(
        ["method", "size"], verify_integrity=True
    )
    for (m, size), row in check.iterrows():
        k = p.loc[:, [(m, f"{size:g}", key, "raw") for key in names]].to_numpy().T
        if (
            hashlib.sha256(np.ascontiguousarray(k).tobytes()).hexdigest()
            != row.prediction
        ):
            raise ValueError("Changed forecast")
    lookup = HERE.parent / "current_v17/recon_vectors.csv.gz"
    ref = pd.read_csv(
        lookup, keep_default_na=False, float_precision="round_trip"
    ).set_index("gene", verify_integrity=True)
    d = pd.DataFrame({k: ref[[f"fold{i}-{k}" for i in range(3)]].mean(1) for k in REF})
    original = (
        pd.read_csv(
            HERE.parent / "mechanisms/direction.csv", float_precision="round_trip"
        )
        .set_index("gene")
        .direct
    )
    np.testing.assert_allclose(
        d.direct.reindex(p.index), original.reindex(p.index), equal_nan=True
    )
    shared = p.index.intersection(d.index)
    if len(shared) != 940:
        raise ValueError("Landmarks")
    return names, p.loc[shared], d.loc[shared]


def vectors(names, p, d):
    keys = []
    rows = []
    for (m, s, key, mode), vec in p.items():
        keys.append((m, s, mode, names[key]))
        rows.append(unit(vec.to_numpy()))
    for (m, s, mode), part in p.T.groupby(level=[0, 1, 3], sort=False):
        if m == OBSERVED:
            continue
        pair = part.droplevel([0, 1, 3]).loc[[A, B]].to_numpy()
        x = unit(pair)
        v = (
            unit(x.sum(0))
            if np.all(np.linalg.norm(x, axis=1) > 0.9)
            else np.zeros(x.shape[1])
        )
        rows.append(v)
        keys.append((m, s, mode, MIX))
    for k in REF:
        keys.append(("Opposite disease", "1", "axis", k))
        rows.append(unit(-d[k].to_numpy()))
    if len(set(d.index) & set(ACTIVITY)):
        keys.append((POS, "1", "axis", POS))
        rows.append(unit(d.index.isin(ACTIVITY).astype(float)))
    if len(keys) != len(set(keys)):
        raise ValueError("Duplicate")
    return keys, np.stack(rows)


def compare(z, keys, rows, panel):
    allocations, per_letter, drop = measured(z.to_numpy())
    indices = ["".join(str(1 + t) for t in g) for g in GROUPS]
    candidate = np.linalg.norm(rows, axis=1) > 0.9
    ref = unit(allocations)
    if (np.linalg.norm(ref, axis=1) < 0.9).any():
        raise ValueError("No measured difference")
    cosine = rows @ ref.T
    loo = rows @ unit(drop).T
    # Compare direction on the gene-demeaned vectors, using a small zero tolerance for roundoff.
    prod = np.sign(np.where(np.abs(rows) > 1e-12, rows, 0)) * np.sign(
        np.where(np.abs(ref[-1]) > 1e-12, ref[-1], 0)
    )
    used = (prod != 0).sum(1)
    signs = np.divide(
        (prod > 0).sum(1), used, out=np.full(len(rows), np.nan), where=used > 0
    )
    rank = (cosine >= cosine[:, [-1]] - 1e-12).sum(1)
    consistency = (unit(per_letter) * unit(drop)).sum(1)
    base = pd.DataFrame(keys, columns=["method", "size", "mode", "input"])
    base.insert(0, "panel", panel)
    sel = base.assign(
        genes=len(z),
        defined=candidate,
        cosine=np.where(candidate, cosine[:, -1], np.nan),
        directions=used,
        concordance=signs,
        at_least_observed=np.where(candidate, rank, np.nan),
        **{
            "omit_" + k: np.where(candidate, v, np.nan)
            for k, v in zip("ABC", loo.T, strict=True)
        },
    )
    dist = base.assign(
        **{
            j: np.where(candidate, v, np.nan)
            for j, v in zip(indices, cosine.T, strict=True)
        }
    )
    stability = pd.DataFrame(
        {"panel": panel, "letter": list("ABC"), "agreement_with_others": consistency}
    )
    return sel, dist, stability


def evaluate(report):
    def one(panel, method, drug=MIX, mode="centered"):
        mask = (
            report.panel.eq(panel)
            & report.method.eq(method)
            & report["input"].eq(drug)
            & report["mode"].eq(mode)
            & report["size"].eq("1")
        )
        if mask.sum() != 1 or not report.defined[mask].item():
            return None
        return report.loc[mask].iloc[0]

    log = []
    for i, panel in enumerate(PANEL):
        primary = one(panel, MAIN)
        rivals = [
            (FP, MIX, "centered"),
            (OBS, MIX, "centered"),
            (OBSERVED, "rolipram", "centered"),
            (MAIN, "forskolin", "centered"),
            (MAIN, "rolipram", "centered"),
        ]
        if i == 0:
            rivals.append((POS, POS, "axis"))
        for m, drug, mode in rivals:
            comp = one(panel, m, drug, mode)
            gain = (
                None
                if primary is None or comp is None
                else primary.cosine - comp.cosine
            )
            stable = primary is not None and (
                i == 1
                or (
                    primary.cosine > 0
                    and min(primary.omit_A, primary.omit_B, primary.omit_C) > 0
                    and primary.at_least_observed == 1
                )
            )
            log.append(
                {
                    "panel": panel,
                    "method": m,
                    "comparison": drug,
                    "difference": gain,
                    "stable": stable,
                    "passed": stable
                    and gain is not None
                    and (gain > 0 if i else gain >= 0.05),
                }
            )
    return pd.DataFrame(log)


def known_validation(keys, rows, panel):
    x = dict(zip(keys, rows, strict=True))
    log = []
    for (m, s, mode, k), v in x.items():
        if m == OBSERVED or (OBSERVED, s, mode, k) not in x:
            continue
        y = x[OBSERVED, s, mode, k]
        if np.linalg.norm(y) < 0.9:
            raise ValueError("Absent reference")
        log.append(
            {
                "panel": panel,
                "method": m,
                "size": s,
                "mode": mode,
                "drug": k,
                "agreement": v @ y if np.linalg.norm(v) > 0.9 else None,
            }
        )
    return pd.DataFrame(log)


def run(data, write):
    names, p, d = predictions(HERE / "forecasts.csv.gz")
    lib, z = read(data)
    land = p.index.intersection(z.index)
    if len(land) < 800:
        raise ValueError("Too few available measurements")
    delta = z.iloc[:, 3:].mean(axis=1) - z.iloc[:, :3].mean(axis=1)
    labels = pd.DataFrame({"gene": list(ACTIVITY)})
    labels["landmark"] = labels.gene.isin(land)
    labels["change"] = labels.gene.map(delta)
    labels["percentile"] = labels.gene.map(delta.rank(pct=True))
    log = []
    records = []
    for i, panel in enumerate(PANEL):
        target = land if not i else land[~land.isin(ACTIVITY)]
        keys, x = vectors(names, p.loc[target], d.loc[target])
        log.append(
            (*compare(z.loc[target], keys, x, panel), known_validation(keys, x, panel))
        )
        rank = keys.index((MAIN, "1", "centered", MIX))
        per = pd.DataFrame(
            {
                "panel": panel,
                "gene": target,
                "mixture": x[rank],
                "observed": unit(delta.loc[target].to_numpy()),
            }
        )
        per["cosine_contribution"] = per.mixture * per.observed
        records.append(per)
    results, reference, stability, known = [
        pd.concat(v, ignore_index=True) for v in zip(*log, strict=True)
    ]
    gate = evaluate(results)
    for name, frame in {
        "libraries.csv": lib,
        "activity.csv": labels,
        "cosines.csv": results,
        "allocations.csv.gz": reference,
        "stability.csv": stability,
        "observed_check.csv": known,
        "requirements.csv": gate,
        "genes.csv.gz": pd.concat(records, ignore_index=True),
    }.items():
        save(name, frame, write)
    print(
        "mapped",
        len(land),
        "shared controls",
        labels.landmark.sum(),
        "retain",
        gate.passed.all(),
    )
    print(
        results.loc[
            results.method.eq(MAIN) & results["input"].eq(MIX) & results["size"].eq("1")
        ].to_string(index=False)
    )
    print(gate.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    run(args.data, args.write)
