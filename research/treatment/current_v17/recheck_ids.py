"""Recover the eligible material using only SID and CID, plus the first tau call."""

import argparse
import csv
import gzip
import importlib.util
import json
import sys
from pathlib import Path

import pandas as pd
from three_base import HERE, B, D, L, N, save, stamp, table

P = HERE / "recheck"
ROOT = HERE.parent / "original_screens"
ROOTS = [p / "original_screens" for p in (L, B, N)]
sys.path.insert(0, str(ROOT))
spec = importlib.util.spec_from_file_location("screen_joint", ROOT / "evaluate.py")
calls = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calls)

AIDS = {
    "copd": [720511, 743267, 743402],
    "osteo": [588674, 624132, 624133, 624134],
    "alz": [1468, 1460, 1463],
}
PANEL = {"copd": "airway", "osteo": "bone", "alz": "tau"}[D]
FIRST, *LATER = AIDS[D]
EXTRA = [v[0] for k, v in AIDS.items() if k != D] + [588342, 1006, 1285, 1276]
OPTIONAL = [720490, 720724, 743415] if D == "osteo" else []
COUNTS = {720511: 347982, 588674: 357287, 1468: 275712}


def inventory():
    x = pd.concat([table(root / "files.csv") for root in ROOTS])
    return x.set_index("aid", verify_integrity=True)


def raw(folder, i):
    return folder / "screens" / f"{i}.csv.gz"


def scripts():
    return {
        p.name: stamp(p)
        for p in [
            HERE / "RECHECK_PLAN.md",
            HERE / "recheck_ids.py",
            ROOT / "evaluate.py",
            ROOT / "match.py",
            ROOT.parent / "shared_tests/eligibility.py",
        ]
    }


def read(folder, i):
    f = raw(folder, i)
    expected = inventory().loc[i]
    if stamp(f) != expected.sha256:
        raise ValueError("Changed assay " + str(i))
    count = 0
    with gzip.open(f, "rt", encoding="utf8", newline="") as z:
        reader = csv.reader(z)
        h = next(reader)
        if h[:6] != [
            "PUBCHEM_RESULT_TAG",
            "PUBCHEM_SID",
            "PUBCHEM_CID",
            "PUBCHEM_EXT_DATASOURCE_SMILES",
            "PUBCHEM_ACTIVITY_OUTCOME",
            "PUBCHEM_ACTIVITY_SCORE",
        ] or len(h) != len(set(h)):
            raise ValueError("Unexpected PubChem fields")
        for data in reader:
            if not data or not data[0].isdigit():
                continue
            count += 1
            if (
                len(data) != len(h)
                or not data[1].isdigit()
                or (data[2] and not data[2].isdigit())
            ):
                raise ValueError("Submission key")
            yield int(data[1]), data[2], data[3], h, data
    if count != expected.rows:
        raise ValueError("Changed data count")


def discovery(d):
    if D == "alz":
        return calls.inhibitor(d)
    return calls.replicated(PANEL, d)


def selection(folder):
    candidates = []
    seen = set()
    totals = {}
    for sid, cid, smile, h, row in read(folder, FIRST):
        if sid in seen:
            raise ValueError("Repeated SID")
        seen.add(sid)
        first = discovery(dict(zip(h, row, strict=True)))
        totals[first] = totals.get(first, 0) + 1
        if D != "alz" or first == calls.YES:
            candidates.append((sid, cid, smile, first))
    if len(seen) != COUNTS[FIRST]:
        raise ValueError("Different first assay")
    ids = pd.DataFrame(candidates, columns=["sid", "cid", "submitted", "first"])
    later = []
    for i in LATER:
        lookup = {}
        for s, c, *_ in read(folder, i):
            if s in lookup:
                raise ValueError("Repeated follow-up SID")
            lookup[s] = c
        later.append(lookup)
    ok = ids.cid.ne("")
    present = ok.copy()
    details = {}
    for aid, index in zip(LATER, later, strict=True):
        ids[str(aid)] = ids.sid.map(index)
        present &= ids[str(aid)].notna()
        ok &= ids[str(aid)].eq(ids.cid)
        details[str(aid)] = {
            "submitted": len(index),
            "both": int(ids.sid.isin(index).sum()),
        }
    ids["all_sid"] = present
    ids["same_cid"] = ok
    ids["pool"] = ok & (ids["first"].eq(calls.YES) if D == "alz" else True)
    first = ids["first"].eq(calls.YES)
    report = {
        "n": len(seen),
        "primary": FIRST,
        "all_calls": totals,
        "follow": details,
        "considered": len(ids),
        "match": int(present.sum()),
        "matching_id": int(ok.sum()),
        "different_cid": int((present & ~ok).sum()),
        "no_cid": int(ids.cid.eq("").sum()),
        "first_total": int(first.sum()),
        "first_matched": int((first & ok).sum()),
        "first_missing": int((first & ~ok).sum()),
        "first_incomplete": int((~ok).sum()),
    }
    if not report["first_total"] == totals[calls.YES]:
        raise ValueError("Wrong pass total")
    return ids[
        present | first | ids.sid.isin(set.intersection(*(set(g) for g in later)))
    ].sort_values("sid", ignore_index=True), report


def hashes():
    return {
        "code": scripts(),
        "samples": stamp(P / "samples.csv.gz"),
        "sources": {
            str(i): inventory().at[i, "sha256"]
            for i in [FIRST, *LATER, *OPTIONAL, *EXTRA]
        },
    }


def frozen():
    r = json.loads((P / "source.json").read_text())
    if r["hashes"] != hashes():
        raise ValueError("Changed sample list")
    x = table(P / "samples.csv.gz", dtype={"cid": str})
    return x[x.pool].copy().reset_index(drop=True)


def run(folder, check):
    x, report = selection(folder)
    save(P / "samples.csv.gz", x, check)
    save(P / "source.json", {"hashes": hashes(), "counts": report}, check)
    y = frozen()
    cids = sorted({int(c) for c in y.cid})
    path = P / "index"
    path.mkdir(exist_ok=True, parents=True)
    if not check:
        (path / "cids").write_text("".join(str(c) + "\n" for c in cids))
    elif (path / "cids").read_text().splitlines() != list(map(str, cids)):
        raise ValueError("Changed CID list")
    print(
        D, len(y), len(cids), report["first_total"], report["first_matched"], flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
