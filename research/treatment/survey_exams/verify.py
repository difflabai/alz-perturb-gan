"""Verify observations in memory against public count tables and a second XPT reader."""

import numpy as np
import pandas as pd

from select_users import HERE, MODULES, SET, read_args, read_module, sources

# The 2013–14 femur file and its online table differ. Compare against both
# vintages explicitly. Never relax the codebook test for other years.
FILE_H = {
    "DXAFMRST": {"1": 3127, "2": 176},
    "DXXFMBCC": {"0": 3127, "1": 0, "2": 4, "6": 169},
    "DXXOFBMD": {"range": 3127},
    "DXXNKBMD": {"range": 3127},
}


def compare(cache, alternate=False):
    table = pd.read_csv(
        HERE / "codebook.csv", dtype={"code": str}, keep_default_na=False
    )
    count = 0
    for module in MODULES:
        rows = table[table.module == module]
        if len(rows) == 0 and not alternate:
            continue
        frame = read_module(cache, module)
        for cycle in SET["cycles"]:
            v = frame.loc[frame.cycle == cycle].reset_index(drop=True)
            for name, g in rows[rows.cycle.eq(cycle)].groupby("field"):
                col = v[name]
                if module == "DXXFEM" and cycle == "H":
                    recorded = dict(zip(g.code, g["count"]))
                    recorded.update(FILE_H[name])
                    g = pd.DataFrame(
                        {"code": list(recorded), "count": list(recorded.values())}
                    )
                nonempty = (
                    (col.notna() & col.ne("")) if col.dtype == object else col.notna()
                )
                if nonempty.sum() != g["count"].sum():
                    raise ValueError(f"Codebook total differs for {name} in {cycle}")
                for k, n in zip(g.code, g["count"]):
                    if (
                        k != "range"
                        and col.eq(k if col.dtype == object else float(k)).sum() != n
                    ):
                        raise ValueError(
                            f"Codebook frequency differs for {name} in {cycle}"
                        )
            if alternate:
                import pyreadstat

                ref, _ = pyreadstat.read_xport(
                    str(cache / f"{module}_{cycle}.xpt"), encoding="ISO-8859-1"
                )
                ref.columns = ref.columns.str.upper()
                for name in ["SEQN", *MODULES[module].split()]:
                    a, b = v[name], ref[name]
                    if a.dtype == object:
                        ok = a.fillna("").str.strip().eq(b.fillna("").str.strip()).all()
                    else:
                        ok = np.allclose(a, b, atol=0, rtol=1e-12, equal_nan=True)
                    if not ok:
                        raise ValueError(f"Decoding mismatch for {name} in {cycle}")
                    count += len(a)
    print(
        "Checked",
        len(table),
        "codebook entries and",
        count,
        "data fields with the optional second reader.",
    )


if __name__ == "__main__":
    args = read_args()
    sources(args)
    compare(args.cache, args.second_reader)
