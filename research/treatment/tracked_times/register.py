"""Apply the original identity filters to the full development list as well."""

import argparse
import os
import sys
from pathlib import Path

import pandas as pd

from panels import dump, read

ROOT = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
sys.path.insert(0, str(ROOT.parent / "outside_growth"))
os.environ["CACHE"] = os.environ["EPA"]
import link
import registries as reg


def main(check):
    t = read("../growth_transfer/families.csv")
    desired = reg.products()
    for r in t[t.role.isin(["development", "related"])].itertuples():
        if r.inchikey in desired:
            raise ValueError(r)
        desired[r.inchikey] = {
            "key": r.key,
            "name": r.name,
            "inchikey": r.inchikey,
            "studies": r.sites,
            "held": "",
        }
    if len(desired) != len(t):
        raise ValueError(len(desired))
    if reg.rdBase.rdkitVersion != "2025.09.6":
        raise ValueError("rdkit")
    with reg.rdBase.BlockLogs():
        matches, _counts = reg.identities(
            desired, reg.catalog(reg.CACHE / "chemical.sql")
        )
    m = pd.DataFrame(matches)
    q = pd.DataFrame(reg.sample_quality(set(m.dtxsid)))
    m["chid"] = m.chid.astype(int)
    m.studies = m.studies.replace("", float("nan"))
    frames = {"matched.csv": m, "quality.csv.gz": q}
    link.read = lambda filename: frames[filename].copy()
    link.RAW = Path(os.environ["CELL"]) / "parsed"
    v = link.samples()
    ids = read("../outside_growth/samples.csv.gz")
    a = v[v.key.isin(ids.key)].reset_index(drop=True)
    pd.testing.assert_frame_equal(a, ids, check_exact=True, check_dtype=False)
    for fn, y in [("matched.csv", m), ("quality.csv.gz", q), ("samples.csv.gz", v)]:
        dump(fn, y, check)
    print(
        len(t),
        len(m),
        len(q),
        len(v),
        t[t.key.isin(v.key)].role.value_counts().to_dict(),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    main(not p.parse_args().write)
