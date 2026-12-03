"""Check all frozen marketed predictions against the original Kondo library.

Reproducible offline inputs: chemicals 1.5.2 Identifiers TSV files, FDA GSRS
2026-08-04 UNII names and records, and repository source files. Supply the
directory containing the two archives.
"""

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import re
import unicodedata
import zipfile
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

RDLogger.DisableLog("rdApp.*")
UNCHARGER = rdMolStandardize.Uncharger()
HERE = Path(__file__).resolve().parent


def records(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def tsv(archive, prefix):
    z = zipfile.ZipFile(archive)
    name = next(s for s in z.namelist() if s.startswith(prefix))
    with z.open(name) as raw:
        yield from csv.DictReader(
            io.TextIOWrapper(raw, encoding="utf-8-sig", errors="replace"),
            delimiter="\t",
        )


def norm(name):
    return " ".join(
        unicodedata.normalize("NFKC", name)
        .translate(str.maketrans({"‐": "-", "–": "-", "’": "'"}))
        .upper()
        .split()
    )


salt_words = (
    "HYDROCHLORIDE",
    "HCL",
    "DIHYDROCHLORIDE",
    "TRIHYDROCHLORIDE",
    "HYDROBROMIDE",
    "SODIUM",
    "POTASSIUM",
    "DISODIUM",
    "TRISODIUM",
    "CALCIUM",
    "MAGNESIUM",
    "HYDRATE",
    "MONOHYDRATE",
    "DIHYDRATE",
    "TRIHYDRATE",
    "HEMIHYDRATE",
    "ANHYDROUS",
    "MESYLATE",
    "BESYLATE",
    "MALEATE",
    "FUMARATE",
    "SUCCINATE",
    "CITRATE",
    "TARTRATE",
    "BITARTRATE",
    "EDISYLATE",
    "SULFATE",
    "SULPHATE",
    "BISULFATE",
    "FOSFATE",
    "PHOSPHATE",
    "DIPHOSPHATE",
    "NITRATE",
    "TOSYLATE",
    "PAMOATE",
    "LACTATE",
    "ACETATE",
    "MONOSODIUM",
    "HYCLATE",
    "HYDROCHLORIDE SALT",
)
salt_re = re.compile(r"(?:^|\s)(?:" + "|".join(salt_words) + r")(?:\s|$)")


def queries(name):
    s = norm(name)
    bare = re.sub(r"\s*\(\+/-\)\s*$", "", s).strip()
    root = bare
    while True:
        new = " ".join(salt_re.sub(" ", root).split())
        if new == root:
            break
        root = new
    names = {s: "full"}
    if bare != s:
        names[bare] = "explicit racemate name"
    if root and bare != root:
        names[root] = "salt-name hypothesis"
    return names


@lru_cache(None)
def fragments(smiles):
    m = Chem.MolFromSmiles(smiles)
    if m is None:
        return []
    parts = []
    for frag in Chem.GetMolFrags(m, asMols=True):
        if any(a.GetAtomicNum() == 6 for a in frag.GetAtoms()):
            un = UNCHARGER.uncharge(frag)
            parts.append(
                (frag.GetNumHeavyAtoms(), Chem.MolToSmiles(un), Chem.MolToInchiKey(un))
            )
    if not parts:
        return []
    parts.sort(reverse=True)
    return [
        (key, sm, tuple(p[1] for p in parts if p[1] != sm))
        for _, sm, key in parts
        if key
    ]


def write(path, rows, keys):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def main(repo, archives, output):
    output.mkdir(parents=True, exist_ok=True)
    market = records(repo / "amyloid_model/marketed_predictions.csv")
    primary = [
        r for r in records(repo / "amyloid/primary.csv") if r["vehicle"] == "False"
    ]
    ik = {r["name"]: r for r in records(repo / "amyloid/identities.csv")}
    source_names = {r["screen_name"] for r in primary}
    market_names = {n.strip() for r in market for n in r["ingredient"].split("|")}
    all_names = market_names | source_names
    qry = {q for name in all_names for q in queries(name)}
    # Query complete synonym files locally, preserving ambiguous names.
    unii = defaultdict(set)
    for r in tsv(archives / "UNIIs_20260804.zip", "UNII_Names_"):
        q = norm(r["NAME"])
        if q in qry:
            unii[q].add(r["UNII"])
    wanted = {u for vs in unii.values() for u in vs}
    urec = {
        r["UNII"]: r
        for r in tsv(archives / "UNII_Data_20260804.zip", "UNII_Records_")
        if r["UNII"] in wanted
    }
    chemistry = defaultdict(set)
    files = sorted(
        (
            Path(importlib.util.find_spec("chemicals").origin).parent / "Identifiers"
        ).glob("chemical identifiers*.tsv")
    )
    for path in files:
        for line in path.open():
            cols = line.rstrip("\n").split("\t")
            if len(cols) < 9:
                continue
            hits = qry.intersection(norm(n) for n in cols[7:]) | (qry & {cols[1]})
            if hits:
                key = (cols[0], cols[1], cols[4], cols[6])
                for q in hits:
                    chemistry[q].add(key)

    def sources(n):
        for q, mode in queries(n).items():
            for u in sorted(unii[q]):
                row = urec.get(u, {})
                yield (
                    mode,
                    "FDA GSRS",
                    u,
                    row.get("RN", ""),
                    row.get("SMILES", ""),
                    q,
                    len(unii[q]),
                )
            for cid, cas, sm, key in sorted(chemistry[q]):
                yield mode, "chemicals", cid, cas, sm, q, len(chemistry[q])

    index = defaultdict(list)
    unii_index = defaultdict(list)
    keys_by_target = {}
    for m in market:
        k, sm, fr = fragments(m["parent"])[0]
        keys_by_target[m["rank"]] = k
        index[k.split("-")[0]].append((m, k))
        for name in m["ingredient"].split(" | "):
            for q, t in queries(name).items():
                for u in unii[q]:
                    unii_index[u].append((m, t, q, len(unii[q])))
    hits = defaultdict(set)
    coverage = []
    for n in sorted(source_names):
        exact = ik.get(n, {})
        provenance = list(sources(n))
        if exact.get("n_compounds") == "1" and exact.get("smiles"):
            provenance.append(
                (
                    "full",
                    "Kondo PubChem snapshot",
                    exact["cid"],
                    "",
                    exact["smiles"],
                    n,
                    1,
                )
            )
        scored = 0
        for mode, source, code, cas, smi, q, multiplicity in provenance:
            if source == "FDA GSRS":
                for m, other_mode, other_q, other_count in unii_index[code]:
                    reason = (
                        "exact UNII"
                        if mode == other_mode == "full"
                        and multiplicity == other_count == 1
                        else "UNII name hypothesis"
                    )
                    hits[(int(m["rank"]), m["ingredient"], n)].add(
                        (
                            reason,
                            source,
                            mode,
                            code,
                            cas,
                            "",
                            q,
                            other_q,
                            str(multiplicity),
                        )
                    )
            mols = fragments(smi) if smi else []
            if not mols:
                continue
            scored += int(mode == "full")
            for key, sm, other in mols:
                for m, k in index[key.split("-")[0]]:
                    reason = (
                        "full active-moiety InChIKey"
                        if k == key
                        else "connectivity only"
                    )
                    hits[(int(m["rank"]), m["ingredient"], n)].add(
                        (
                            reason,
                            source,
                            mode,
                            code,
                            cas,
                            " + ".join(other),
                            q,
                            key,
                            str(multiplicity),
                        )
                    )
        coverage.append(
            {
                "screen_name": n,
                "source_rows": "|".join(
                    r["source_row"] for r in primary if r["screen_name"] == n
                ),
                "full_name_structure_records": scored,
                "pubchem_multiplicity": exact.get("n_compounds", ""),
                "fda_full_name_uniis": "|".join(sorted(unii[norm(n)])),
                "chemicals_full_name_records": len(chemistry[norm(n)]),
            }
        )
    rows = []
    for (rank, ingredient, n), evidence in sorted(hits.items()):
        for reason, source, mode, code, cas, fr, q, detail, mult in sorted(evidence):
            rows.append(
                {
                    "rank": rank,
                    "ingredient": ingredient,
                    "screen_name": n,
                    "comparison": reason,
                    "source": source,
                    "query_type": mode,
                    "record_id": code,
                    "cas": cas,
                    "other_organic_fragments": fr,
                    "query": q,
                    "match_detail": detail,
                    "source_multiplicity": mult,
                }
            )
    write(output / "registry_matches.csv", rows, list(rows[0]))
    write(output / "registry_coverage.csv", coverage, list(coverage[0]))
    summary = {
        "candidate_parents": len(market),
        "screen_pharmaceutical_rows": len(primary),
        "screen_distinct_names": len(source_names),
        "screen_names_with_any_full_name_structure": sum(
            c["full_name_structure_records"] > 0 for c in coverage
        ),
        "potential_pairs": len(hits),
        "inputs": {
            f.name: hashlib.sha256(f.read_bytes()).hexdigest()
            for f in [
                *files,
                archives / "UNII_Data_20260804.zip",
                archives / "UNIIs_20260804.zip",
                repo / "amyloid/primary.csv",
                repo / "amyloid/identities.csv",
                repo / "amyloid_model/marketed_predictions.csv",
            ]
        },
    }
    (output / "registry_receipt.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "inputs"}))
    print("\n".join(f"{r} {i} | {n}" for r, i, n in sorted(hits)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "archives",
        type=Path,
        help="Directory containing the two FDA 2026-08-04 UNII archives",
    )
    parser.add_argument("--output", type=Path, default=HERE)
    args = parser.parse_args()
    main(HERE.parent, args.archives, args.output)
