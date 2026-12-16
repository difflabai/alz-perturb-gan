"""Extend retrieval only. A synonym is never proof of the administered drug."""

import argparse
import hashlib
from collections import defaultdict
from pathlib import Path

import pandas as pd

from search import BASE, HERE, norm, rows, setup, table

DIGEST = "be65749aa1dbcc68d0930f8ac18126cec5c2bc2c0f232f11e8530dad4ba0585c"


def terms(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != DIGEST:
        raise ValueError("Check Open Targets 26.09")
    data = pd.read_parquet(path)
    _, _, _, index, _ = setup()
    q = data[data.id.isin(index) | data.parentId.isin(index)]
    parents = {
        r["key"]: r["inchikey"]
        for r in rows(BASE / "extended/enrolled.csv")
        if r["key"] in index
    }
    if parents != {r.id: r.inchiKey for r in q.itertuples() if r.id in index}:
        raise ValueError("Changed parent structure")
    result = defaultdict(set)
    for row in q.itertuples():
        key = row.id if row.id in index else row.parentId
        for kind, ls in [
            ("ingredient", [{"label": row.name, "source": "ChEMBL"}]),
            ("synonym", row.synonyms),
            ("brand", row.tradeNames),
        ]:
            for x in ls:
                w = norm(x["label"])
                if (
                    x["source"] != "ChEMBL"
                    or len(w.replace(" ", "")) < 5
                    or not any(c.isalpha() for c in w)
                    or w in index[key]
                ):
                    continue
                result[(key, w)].add((row.id, kind))
    out = []
    for (key, w), rs in sorted(result.items()):
        out.append(
            {
                "key": key,
                "term": w,
                "refs": "|".join(k + " " + s for k, s in sorted(rs)),
            }
        )
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("catalogue", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    target = HERE / "aliases.csv"
    blob = table(terms(a.catalogue))
    if a.check:
        if blob != target.read_bytes():
            raise ValueError("Changed aliases")
    else:
        target.write_bytes(blob)
