"""Reserve the prior-use candidates and exclude all their families without grading."""

import argparse
import csv
import gzip
import hashlib
import json
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

HERE = Path(__file__).resolve().parent
P = HERE / "prior_use"
K = HERE / "recheck"
with_market = HERE.parent / "repurpose"
sys.path.insert(0, str(with_market))
import market

sys.path.pop(0)
if Path(market.__file__).resolve() != with_market / "market.py":
    raise ValueError("Unexpected product code")

SOURCE = {
    "structure.pgdump": "5afea88f6a1916f250c28c10ab988e7464ca6fd5ccf2c42f080600473de732dc",
    "structures.smiles.tsv": "5b81423a2ec1e2766e9666ec4a172d5a5b47045ea2cc032d1ba06085956bc1fc",
    "structures.molV3.sdf.gz": "52fa2938e266a99bfe1c843aa32f0c90c458a05a858d4705ec08c8fb8f90aa13",
    "FDA_Approved.csv": "e645cf89a6f2f01317b9a42354ba761c13b21908c0212444f6aead0791a88186",
    "EMA_Approved.csv": "58e32326c89fa4f1901e51303c92fa77c685e82bf3bb79b05fee87ef155d0de8",
    "PMDA_Approved.csv": "b88d9bb693e015a31dd838bcb7ec6033cb472216adc3946da2891d90236e1e9b",
}
ROSTER = P / "roster.json"
PLAN = HERE / "PRIOR_USE_PLAN.md"
RECORDS = [
    "candidates",
    "holdout",
    "structures",
    "listing",
    "chembl",
    "all_matches",
    "identity",
]
INPUTS = [
    PLAN,
    HERE / "PRIOR_IDENTITY.md",
    HERE / "prior_use.py",
    with_market / "market.py",
    K / "materials.json",
    K / "materials.csv.gz",
    K / "keys.csv.gz",
]


def stamp(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read(p, **kw):
    return pd.read_csv(p, float_precision="round_trip", keep_default_na=False, **kw)


def save(p, x, check):
    data = (
        x.to_csv(index=False, lineterminator="\n", float_format="%.17g")
        if isinstance(x, pd.DataFrame)
        else json.dumps(x, sort_keys=True, indent=2, allow_nan=False) + "\n"
    ).encode()
    if p.suffix == ".gz":
        data = gzip.compress(data, mtime=0)
    if check:
        if data != p.read_bytes():
            raise ValueError("Changed " + p.name)
    else:
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_bytes(data)


def source():
    ref = json.loads((K / "materials.json").read_text())
    if any(stamp(K / n) != ref[n] for n in ["materials.csv.gz", "keys.csv.gz"]):
        raise ValueError("Wrong structure file")
    k = read(K / "keys.csv.gz")
    r = read(
        K / "materials.csv.gz",
        usecols=["key", "sid", "cid", "previous", "phase4", "include"],
    )
    t = k.merge(
        r[r.include].drop(columns="include"),
        how="left",
        on=["key", "sid", "cid"],
        validate="1:1",
    )
    if (
        len(t) != r.include.sum()
        or t.isna().any().any()
        or not t.key.is_unique
        or not t.key.is_monotonic_increasing
        or not t.family.ne("").all()
        or not t.groupby("family").fold.nunique().eq(1).all()
    ):
        raise ValueError("Wrong roster")
    with rdBase.BlockLogs():
        if [Chem.MolToInchiKey(Chem.MolFromSmiles(x)) for x in t.smiles] != list(t.key):
            raise ValueError("Identity drift")
    t["earlier"] = t.phase4 | t.previous.ne("")
    return t


def chembl(file, keys):
    sql = """SELECT DISTINCT s.standard_inchi_key AS key,d.chembl_id AS chembl,d.pref_name AS name,d.max_phase AS phase,d.withdrawn_flag AS withdrawn,
    g.standard_inchi_key AS parent,m.chembl_id AS parent_id,m.pref_name AS parent_name,m.max_phase AS parent_phase,m.withdrawn_flag AS parent_withdrawn,
    m.veterinary AS veterinary,m.therapeutic_flag AS therapeutic,m.first_approval AS first_year
    FROM compound_structures s JOIN molecule_dictionary d ON d.molregno=s.molregno
    LEFT JOIN molecule_hierarchy h ON h.molregno=s.molregno
    LEFT JOIN molecule_dictionary m ON m.molregno=h.parent_molregno
    LEFT JOIN compound_structures g ON g.molregno=m.molregno
    WHERE s.standard_inchi_key=? ORDER BY chembl,parent_id"""
    db = sqlite3.connect(file.resolve().as_uri() + "?immutable=1&mode=ro", uri=True)
    try:
        if not db.execute("SELECT 1 FROM version WHERE name='ChEMBL_37'").fetchone():
            raise ValueError("Use ChEMBL 37")
        hits = []
        for key in sorted(keys):
            rows = db.execute(sql, (key,))
            names = [v[0] for v in rows.description]
            hits.extend(rows.fetchall())
    finally:
        db.close()
    return pd.DataFrame(hits, columns=names).fillna("")


def records(cache):
    # Read COPY text only. Never execute any SQL. pg_restore adds random preamble
    # text so only compare controlled columns and the source archive's digest.
    known = {}
    fields = None
    with (cache / "structures.copy").open() as f:
        for line in f:
            if line.startswith("COPY public.structures ("):
                if fields is not None:
                    raise ValueError("Duplicate structure table")
                fields = line.split("(", 1)[1].split(")", 1)[0].split(", ")
                continue
            if fields is None:
                continue
            if line.strip() == r"\.":
                break
            d = dict(zip(fields, line.rstrip("\n").split("\t"), strict=True))
            identifier = int(d["id"])
            if identifier in known:
                raise ValueError("Duplicate ID")
            known[identifier] = d["inchikey"]
    if sum(len(k) == 27 for k in known.values()) != 4380:
        raise ValueError("DrugCentral data missing")
    return known


def drugcentral(cache, keys):
    if any(stamp(cache / k) != v for k, v in SOURCE.items()):
        raise ValueError("Wrong DrugCentral release")
    explicit = records(cache)
    old = (
        read(cache / "structures.smiles.tsv", sep="\t")
        .set_index("ID", verify_integrity=True)
        .InChIKey
    )
    regions = defaultdict(set)
    for country in ["FDA", "EMA", "PMDA"]:
        with (cache / (country + "_Approved.csv")).open(
            encoding="utf-8-sig", errors="strict"
        ) as fp:
            for r in csv.reader(fp):
                if r:
                    regions[int(r[0])].add(country)
    history = []
    audit = []
    counts = {"records": 0, "unreadable": 0, "empty": 0, "processed": 0}
    with rdBase.BlockLogs(), gzip.open(cache / "structures.molV3.sdf.gz", "rb") as f:
        for m in Chem.ForwardSDMolSupplier(f):
            counts["records"] += 1
            if m is None:
                counts["unreadable"] += 1
                continue
            if not m.GetNumAtoms():
                counts["empty"] += 1
                continue
            drug = int(m.GetProp("ID"))
            name = m.GetProp("PREFERRED_NAME").strip()
            raw = Chem.MolToInchiKey(m)
            Chem.AssignAtomChiralTagsFromMolParity(m, replaceExistingTags=True)
            Chem.AssignStereochemistry(m, cleanIt=True, force=True)
            converted = Chem.MolToInchiKey(m)
            counts["processed"] += 1
            k = explicit.get(drug, "")
            if k not in keys and raw not in keys and converted not in keys:
                continue
            if k in keys and k == converted:
                history.append(
                    {
                        "key": k,
                        "dc": drug,
                        "name": name,
                        "lists": "|".join(sorted(regions.get(drug, []))),
                    }
                )
            audit.append(
                {
                    "dc": drug,
                    "name": name,
                    "initial_key": raw,
                    "with_parity": converted,
                    "explicit": k,
                    "older": old.get(drug, ""),
                    "initial_match": raw in keys,
                    "parity_match": converted in keys,
                    "explicit_match": k in keys,
                    "qualified": k in keys and k == converted,
                }
            )
    if counts["processed"] != 4310:
        raise ValueError("Structure coverage changed")
    return (
        pd.DataFrame(history, columns=["key", "dc", "name", "lists"]).sort_values(
            ["key", "dc"]
        ),
        pd.DataFrame(audit).sort_values("dc"),
        counts,
    )


def pharma_uses(ch):
    # Preserve parent-only records, including mismatches and missing phase metadata.
    return ch[["phase", "parent_phase"]].replace("", np.nan).astype(float).max(axis=1)


def panel(t, ch, dc):
    found = pharma_uses(ch)
    if set(ch.key[found.eq(4)]) != set(t.loc[t.phase4, "key"]):
        raise ValueError("Phase 4 mismatch")
    active = set(ch.key[found.ge(0.5)])
    selected = t[t.earlier | t.key.isin(active) | t.key.isin(dc.key)].copy()
    selected["clinical"] = selected.key.isin(active)
    selected["central"] = selected.key.isin(dc.key)
    return selected


def listing(df, ch, dc, products):
    aliases = defaultdict(set)
    for r in ch.itertuples():
        if r.name:
            aliases[market.norm(r.name)].add(r.key)
        if r.parent == r.key and r.parent_name:
            aliases[market.norm(r.parent_name)].add(r.key)
    for r in dc.itertuples():
        if r.name:
            aliases[market.norm(r.name)].add(r.key)
    aliases.pop("", None)
    rows = []
    keep = set(df.key)
    for path, fn in zip(market.FILES, (market.usa, market.canada), strict=True):
        if stamp(products / path) != market.FILES[path]:
            raise ValueError("Wrong product archive")
        with ZipFile(products / path) as archive:
            for country, code, ingredient, route in fn(archive):
                name, how = market.match(ingredient, aliases)
                if name:
                    for key in sorted(aliases[name] & keep):
                        rows.append(
                            {
                                "key": key,
                                "name": name,
                                "ingredient": ingredient,
                                "route": route,
                                "country": country,
                                "example": code,
                                "match": how,
                                "ambiguous": len(aliases[name]) > 1,
                            }
                        )
    tab = pd.DataFrame(
        rows,
        columns=[
            "key",
            "name",
            "ingredient",
            "route",
            "country",
            "match",
            "ambiguous",
            "example",
        ],
    )
    return tab.sort_values(list(tab)).drop_duplicates(list(tab)[:-1], ignore_index=True)


def holdout(t, keys):
    r = t[["key", "fold", "family", "order"]].copy()
    r["held"] = t.key.isin(keys)
    r["related"] = t.family.isin(t.loc[r.held, "family"]) & ~r.held
    r["training"] = ~(r.held | r.related)
    if (
        not set(keys) == set(r.key[r.held])
        or r.family[r.training].isin(r.family[r.held]).any()
        or set(r.fold[r.training]) != set(range(4))
    ):
        raise ValueError("Contaminated training set")
    return r


def assign(t, ch, dc, listed):
    u = panel(t, ch, dc)
    allowed = listed.match.eq("literal") & ~listed.ambiguous
    u["product"] = u.key.isin(listed.loc[allowed, "key"])
    u["other_label"] = u.key.isin(listed.loc[~allowed, "key"])
    u["history"] = u.key.isin(dc.key[dc.lists.ne("")])
    u["withdrawal_flag"] = u.key.isin(
        ch.key[ch.withdrawn.eq(1) | ch.parent_withdrawn.eq(1)]
    )

    def names(key):
        preferred = [
            *ch.name[ch.key.eq(key)],
            *dc.name[dc.key.eq(key)],
            *ch.parent_name[ch.key.eq(key) & ch.parent.eq(key)],
        ]
        return next((s for s in preferred if s and s.strip()), "")

    u["name"] = u.key.map(names)
    u["display"] = u.name.where(u.name.ne(""), u.label)
    return u, holdout(t, u.key)


def record():
    return {
        str(p.relative_to(HERE.parent)): stamp(p)
        for p in INPUTS + [P / (k + ".csv") for k in RECORDS]
    }


def frozen():
    r = json.loads(ROSTER.read_text())
    if r["files"] != record() or r["source"] != SOURCE or r["products"] != market.FILES:
        raise ValueError("Roster changed")
    u = read(P / "candidates.csv")
    v = read(P / "holdout.csv")
    t = source()
    pd.testing.assert_frame_equal(v, holdout(t, u.key))
    if set(t.key[t.earlier]) != set(u.key[u.earlier]):
        raise ValueError("Missing known candidates")
    return u, v


def run(db, cache, products, check):
    t = source()
    ch = chembl(db, t.key)
    dc, ids, stats = drugcentral(cache, set(t.key))
    selected = panel(t, ch, dc)
    lab = listing(selected, ch, dc, products)
    u, v = assign(t, ch, dc, lab)
    for name, a in zip(
        RECORDS,
        [
            u,
            v,
            dc,
            lab,
            ch[ch.key.isin(u.key)],
            ch[["key", "chembl", "phase", "parent_id", "parent_phase"]],
            ids,
        ],
        strict=True,
    ):
        save(P / (name + ".csv"), a, check)
    save(
        ROSTER,
        {
            "files": record(),
            "source": SOURCE,
            "products": market.FILES,
            "structures": stats,
            "version": rdBase.rdkitVersion,
        },
        check,
    )
    frozen()
    print(
        "candidates",
        len(u),
        "prior",
        u.earlier.sum(),
        "product",
        u["product"].sum(),
        "families",
        u.family.nunique(),
        "training",
        v.training.sum(),
        "other excluded",
        v.related.sum(),
        stats,
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ["db", "cache", "products"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
