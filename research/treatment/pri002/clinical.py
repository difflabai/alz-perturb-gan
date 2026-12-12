"""Read public PRI-002 source workbooks and cross-check overlapping clinical observations."""

import argparse
import hashlib
from pathlib import Path

import numpy as np
import openpyxl
import pandas as pd
import requests

HERE = Path(__file__).resolve().parent
DIGESTS = {
    4: "37f8fdc3de12af7f04f4228c53a355bb1dbef0a2c88dda4b58cac7104ee7b733",
    5: "b1a933909faca19b542b1bbd10e03dd4a2b26b69ffa2ee66040cda93b8b6e2ea",
}
VISITS = (1, 28, 56)
CORE = ("WL learn", "WL Recall", "CDR-SB", "MMSE")
ADDITIONAL = (
    "TMT-A",
    "TMT-B",
    "Fig Draw",
    "Fig Recall",
    "Clock",
    "WL learn",
    "WL Recall",
    "WMS delayed recall",
)
MEASURES = tuple(dict.fromkeys(CORE + ADDITIONAL))
PAIRS = [("PRI-002", 9), ("Placebo", 10)]


def save(name, data, write):
    filename = HERE / (name + ".csv")
    if write:
        data.to_csv(filename, index=False, float_format="%.10g")
    else:
        pd.testing.assert_frame_equal(
            data.reset_index(drop=True),
            pd.read_csv(filename),
            check_dtype=False,
            rtol=1e-7,
            atol=1e-8,
        )


def workbook(folder, i):
    name = f"41467_2025_59295_MOESM{i}_ESM.xlsx"
    path = folder / name
    if not path.exists():
        link = "https://pmc-oa-opendata.s3.amazonaws.com/PMC12053642.1/" + name
        r = requests.get(link, timeout=60)
        r.raise_for_status()
        assert hashlib.sha256(r.content).hexdigest() == DIGESTS[i]
        folder.mkdir(exist_ok=True, parents=True)
        path.write_bytes(r.content)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGESTS[i]
    return openpyxl.load_workbook(path, read_only=True, data_only=True)


def sheets(folder):
    with_main = workbook(folder, 4)
    with_supp = workbook(folder, 5)
    a = list(with_main["Table 4"].values)
    b = list(with_supp["Table S5"].values)
    c = list(with_main["Figure2_ word list scores"].values)
    with_main.close()
    with_supp.close()
    return a, b, c


def table(rows, names, positions):
    blocks = []
    for (group, n), (header, col) in zip(PAIRS, positions, strict=True):
        assert group in str(rows[header][col])
        assert tuple(rows[header - 1][col + 1 : col + 3 * len(names) + 1 : 3]) == names
        assert all(
            str(rows[header][col + 1 + j]).strip() == f"Day {VISITS[j % 3]}"
            for j in range(3 * len(names))
        )
        codes = [row[col] for row in rows[header + 1 : header + 1 + n]]
        assert len(set(codes)) == len(codes) == n and None not in codes
        values = [
            row[col + 1 : col + 3 * len(names) + 1]
            for row in rows[header + 1 : header + 1 + n]
        ]
        ids = pd.MultiIndex.from_product([[group], codes], names=["arm", "code"])
        blocks.append(
            pd.DataFrame(
                values,
                columns=pd.MultiIndex.from_product([names, VISITS]),
                index=ids,
                dtype=float,
            )
        )
    return pd.concat(blocks)


def figure(rows):
    blocks = []
    for (arm, n), i in zip(PAIRS, [1, 11], strict=True):
        assert arm in str(rows[1][i])
        assert all(
            str(rows[3 + j][0]).strip() == f"Day {day}" for j, day in enumerate(VISITS)
        )
        codes = rows[2][i : i + n]
        assert len(set(codes)) == len(codes) == n and None not in codes
        x = np.array([row[i : i + n] for row in rows[3:6]], float).T
        blocks.append(
            pd.DataFrame(
                x,
                columns=VISITS,
                index=pd.MultiIndex.from_product([[arm], codes], names=["arm", "code"]),
            )
        )
    return pd.concat(blocks)


def comparison(core, other, source, name):
    assert core.index.is_unique and other.index.is_unique
    assert set(core.index) == set(other.index)
    aligned = other.loc[core.index]
    for k in VISITS:
        for arm, n in PAIRS:
            left = core[k].xs(arm, level="arm").to_numpy()
            right = aligned[k].xs(arm, level="arm").to_numpy()
            assert len(right) == len(left) == n
            paired = np.isfinite(left) & np.isfinite(right)
            yield {
                "table_4_against": source,
                "measure": name,
                "visit": k,
                "arm": arm,
                "matched": int(paired.sum()),
                "missing_both": int((~np.isfinite(left) & ~np.isfinite(right)).sum()),
                "missing_one": int((np.isfinite(left) != np.isfinite(right)).sum()),
                "disagree": int((paired & (left != right)).sum()),
            }


def read(folder):
    a, b, c = sheets(folder)
    primary = table(a, CORE, [(3, 0), (2, 15)])
    secondary = table(b, ADDITIONAL, [(2, 0), (16, 0)])
    fig = figure(c)
    checks = list(comparison(primary["WL learn"], fig, "Fig 2", "WL learn"))
    for name in ("WL learn", "WL Recall"):
        checks.extend(comparison(primary[name], secondary[name], "Table S5", name))
    data = pd.concat(
        [primary, secondary.loc[:, ~secondary.columns.isin(primary.columns)]], axis=1
    )
    assert data.shape == (19, 30)
    assert tuple(data.columns.get_level_values(0).unique()) == MEASURES
    return data, pd.DataFrame(checks)


def observed(data):
    rows = []
    for name in MEASURES:
        for k in VISITS:
            for arm, _ in PAIRS:
                x = data[(name, k)].xs(arm, level="arm").dropna()
                rows.append(
                    {
                        "measure": name,
                        "visit": k,
                        "arm": arm,
                        "n": len(x),
                        "mean": x.mean(),
                        "sd": x.std(),
                    }
                )
    return pd.DataFrame(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    frame, checks = read(a.folder)
    obs = observed(frame)
    save("checks", checks, a.write)
    save("observed", obs, a.write)
    print(
        checks.groupby(["table_4_against", "measure"])
        .sum(numeric_only=True)
        .drop(columns="visit")
        .to_string()
    )
    print(obs[obs.measure.isin(CORE)].round(3).to_string(index=False))
