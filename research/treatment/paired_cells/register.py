"""Build the 24-hour paired-cell register using identities and levels only."""

import argparse
import gzip
import hashlib
import json
import os
import sys
from pathlib import Path

import h5py
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
STUDY = json.loads((ROOT / "repurpose/freeze.json").read_text())["study"]
TARGET = {"copd": "A549", "osteo": "THP1", "alz": "NPC"}[STUDY]
SITES = ["LUNG", "BONE", "NEURON"]
TOL = 1.25
GROUP = ["key", "cell_iname"]
COLUMNS = ["key", "name", "cell_iname", "pert_dose", "sig_id", "pert_id", "project"]


def read(path):
    return pd.read_csv(
        path, float_precision="round_trip", keep_default_na=False, na_values=[""]
    )


def write(path, frame, check=False):
    raw = frame.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    if path.suffix == ".gz":
        raw = gzip.compress(raw, mtime=0)
    output(path, raw, check)


def output(path, raw, check=False):
    if check:
        if path.read_bytes() != raw:
            raise ValueError("Stale " + str(path))
    else:
        path.write_bytes(raw)


def metadata(cache):
    """Cache all 24-hour records for the union of the three listed panels."""
    from rdkit import rdBase

    lung = Path(os.environ["LUNG"]) / "research/treatment"
    sys.path[:0] = [str(lung / "lincs"), str(lung / "mechanisms")]
    import catalogue

    with rdBase.BlockLogs():
        lib = catalogue.library()
    info = catalogue.info()
    with h5py.File(Path(os.environ["LINCS"]) / "cp_coeff_mat.gctx") as h:
        ids = h["0/META/COL/id"][:].astype(str).ravel()
        assert len(ids) == len(set(ids)) == 718157
    q = info[
        info.sig_id.isin(ids)
        & info.qc_pass.eq(1)
        & info.pert_time.eq(24)
        & info.pert_dose.gt(0)
    ].copy()
    q = q.merge(lib, on="pert_id", validate="m:1").rename(columns={"key": "inchikey"})
    t = pd.concat(
        [
            read(Path(os.environ[v]) / "research/treatment/extended/enrolled.csv")
            for v in SITES
        ]
    )
    listed = t[t.group.isin(["added", "original"])][
        ["key", "name", "inchikey"]
    ].drop_duplicates()
    assert len(listed) == 593 and listed.key.is_unique and listed.inchikey.is_unique
    q = q.merge(listed, on="inchikey", validate="m:1")
    # The first project code is shared across different lines in e.g. REP.B026.
    q["project"] = (
        q.sig_id.str.split("_")
        .str[0]
        .str.split(".", regex=False)
        .str[0]
        .str.replace(r"\d.*$", "", regex=True)
    )
    assert q.sig_id.is_unique and q.project.ne("").all()
    write(cache / "metadata.csv.gz", q[COLUMNS].sort_values("sig_id"))
    families(cache, t)


def families(cache, t):
    from rdkit import Chem, DataStructs, rdBase
    from rdkit.Chem import rdFingerprintGenerator
    from rdkit.Chem.Scaffolds.MurckoScaffold import GetScaffoldForMol
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    catalog = Path(os.environ["TARGETS"]) / "drug_molecule/00000000.parquet"
    if (
        hashlib.sha256(catalog.read_bytes()).hexdigest()
        != "be65749aa1dbcc68d0930f8ac18126cec5c2bc2c0f232f11e8530dad4ba0585c"
    ):
        raise ValueError("Catalog")
    fmt = ["id", "inchiKey", "canonicalSmiles"]
    db = pd.read_parquet(catalog, columns=fmt).rename(
        columns={"id": "key", "inchiKey": "inchikey"}
    )
    s = (
        t[t.group.isin(["original", "added"]) | t.old_role.eq("fit")][
            ["key", "inchikey"]
        ]
        .drop_duplicates()
        .sort_values("key")
    )
    m = s.merge(db, on=["key", "inchikey"], validate="1:1")
    assert len(m) == len(s)
    fps = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    seen, edges, nodes = {}, [], []
    with rdBase.BlockLogs():
        for i, r in enumerate(m.itertuples()):
            mol = Chem.MolFromSmiles(r.canonicalSmiles)
            fp = fps.GetFingerprint(mol)
            edges.extend(
                (i, j)
                for j in np.flatnonzero(
                    np.array(DataStructs.BulkTanimotoSimilarity(fp, nodes)) >= 0.65
                )
            )
            nodes.append(fp)
            tags = [("inchi", r.inchikey[:14])]
            ring = GetScaffoldForMol(mol)
            if ring.GetNumHeavyAtoms() >= 8:
                tags.append(("scaffold", Chem.MolToSmiles(ring, isomericSmiles=False)))
            for tag in tags:
                edges.append((i, seen.setdefault(tag, i)))
    a, b = zip(*edges, strict=True)
    graph = coo_matrix((np.ones(len(edges)), (a, b)), shape=(len(m), len(m)))
    block = connected_components(graph, directed=False)[1]
    m["cluster"] = m.key.groupby(block).transform("min")
    protected = set(
        m.loc[m.key.isin(t.loc[t.group.isin(["original", "added"]), "key"]), "cluster"]
    )
    m["protected"] = m.cluster.isin(protected)
    write(cache / "families.csv", m[["key", "inchikey", "cluster", "protected"]])


def highest(values):
    if not values:
        return None
    hi = max(values)
    lo = max([d for d in values if 2 * d <= hi], default=None)
    return (hi, lo) if lo is not None else None


def match(values, hi, lo):
    if not values:
        return None
    pair = []
    for wanted in (hi, lo):
        ratio, dose = min((max(wanted / d, d / wanted), d) for d in values)
        if ratio > TOL:
            return None
        pair.append(dose)
    return tuple(pair) if pair[0] >= 2 * pair[1] else None


def questions(q):
    a = read(ROOT / "bounds/decisions.csv")
    a = a[a.peak_min.eq(a.peak_max) & a.peak_min.gt(0)].copy()
    plans = read(ROOT / "bounds/opportunities.csv")
    planned = plans[plans.alternative_pairs.gt(0)].set_index("key")
    m = q[q.key.isin(a.key)].copy()
    m = m[m.pert_dose.le(m.key.map(a.set_index("key").peak_min))]
    strict = m[m.pert_dose.le(10)]
    lookup = {k: v for k, v in strict.groupby("key")}
    looser = m[m.cell_iname == TARGET].groupby("key").pert_dose.agg(list).to_dict()
    result = []
    links = []
    for r in a.sort_values("key").itertuples():
        p = lookup.get(r.key, strict.iloc[:0])
        source = p[p.cell_iname.eq(TARGET)]
        high = highest(source.pert_dose.tolist())
        focus = "observed" if high else "unplanned"
        if r.key in planned.index:
            assert not high
            f = planned.loc[r.key]
            high = (f.hypothetical_high, f.hypothetical_low)
            focus = "planned"
        if (focus == "observed") != (r.result == "Fell short"):
            raise ValueError("Unexpected target pair")
        before = set()
        if focus == "observed":
            before = set(source.loc[source.pert_dose.isin(high), "project"])
        n_any = n_match = n_restricted = 0
        for line, b in p[p.cell_iname != TARGET].groupby("cell_iname"):
            doses = b.pert_dose.tolist()
            best = highest(doses)
            if not best:
                continue
            n_any += 1

            def record(kind, levels, projects, r=r, focus=focus, line=line):
                links.append(
                    {
                        "key": r.key,
                        "name": r.name,
                        "focus": focus,
                        "kind": kind,
                        "cell_iname": line,
                        "high": levels[0],
                        "low": levels[1],
                        "exclude": projects,
                    }
                )

            if focus != "observed":
                record("any", best, "")
            if high:
                near = match(doses, *high)
                if near:
                    n_match += 1
                    record("near", near, "")
                if focus == "observed":
                    pruned = b[~b.project.isin(before)]
                    subset = match(pruned.pert_dose.tolist(), *high)
                    if subset:
                        n_restricted += 1
                        record("distinct", subset, "|".join(sorted(before)))
        wide = highest(looser.get(r.key, []))
        result.append(
            {
                "key": r.key,
                "name": r.name,
                "peak": r.peak_min,
                "focus": focus,
                "high": high[0] if high else np.nan,
                "low": high[1] if high else np.nan,
                "lines_any": n_any,
                "lines_matched": n_match,
                "lines_distinct": n_restricted,
                "new_above_ten": int(bool(wide) and focus != "observed"),
            }
        )
    return pd.DataFrame(result), pd.DataFrame(links)


def frame(q):
    e = read(ROOT / "extended/enrolled.csv")
    listed = e.loc[e.group.isin(["added", "original"]), ["key", "name"]]
    q = q[q.key.isin(listed.key)].sort_values("sig_id")
    assert not q.duplicated("sig_id").any() and set(q.key) == set(listed.key)
    assert set(q.name) == set(listed.name)
    s = read(ROOT / "extended/signatures.csv.gz")
    original = s[s.key.isin(listed.key)].sort_values("sig_id")
    target = q[q.cell_iname.eq(TARGET) & q.pert_dose.le(10)]
    for field in ["sig_id", "key", "pert_id", "pert_dose"]:
        np.testing.assert_array_equal(target[field], original[field])
    return q


def run(cache, check):
    q = frame(read(cache / "metadata.csv.gz"))
    plan, links = questions(q)
    fam = read(cache / "families.csv")
    today = read(ROOT / "extended/enrolled.csv")
    fam = fam[fam.key.isin(today.key)]
    needed = []
    for (key, line), b in links.groupby(["key", "cell_iname"]):
        needed.extend([(key, line, v) for v in set(b.high) | set(b.low)])
    sig = q.merge(
        pd.DataFrame(needed, columns=GROUP + ["pert_dose"]),
        on=GROUP + ["pert_dose"],
        validate="m:1",
    )
    assert not sig.cell_iname.eq(TARGET).any()
    for name, data in [
        ("plan.csv", plan),
        ("matched.csv", links),
        ("sources.csv.gz", sig.sort_values("sig_id")),
        ("families.csv", fam),
    ]:
        if len(data) == 0:
            raise ValueError(name)
        write(HERE / name, data, check)
    print(
        STUDY,
        plan.groupby("focus").agg(
            total=("key", "size"),
            any_pair=("lines_any", lambda a: (a > 0).sum()),
            match=("lines_matched", lambda a: (a > 0).sum()),
            three=("lines_matched", lambda a: (a >= 3).sum()),
            distinct=("lines_distinct", lambda a: (a >= 3).sum()),
        ),
        len(sig),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.prepare:
        args.cache.mkdir(exist_ok=True, parents=True)
        metadata(args.cache)
    run(args.cache, args.check)
