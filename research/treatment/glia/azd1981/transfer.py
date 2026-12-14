"""Forecast across injuries and freeze human exposure scenarios for AZD1981."""

import argparse
import hashlib
import io
import sys
import zipfile
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

HERE = Path(__file__).resolve().parent
BASE = HERE.parents[1]
CHEM = "CHEMBL1914489"
KEY = "JWYIGNODXSRKGP"
HUMAN = BASE / "brain_exposure"
PLASMA = BASE / "plasma"
FILES = {
    "glia/registry.csv": "87d4e5cd2dec40de6a41c3dffe44e6b6bb92247ecb8e01deae6a28d8d45bfe38",
    "glia/forecasts.csv": "22a3c9106dbc7be873b4c9ed53b398d324ed9edd6c5e31916f616fd0b914435f",
    "glia/replicates.csv": "93b8bcad7c78ad7c31f04a360e4a942ed3df01f2cea83fb4e252a4e407de7546",
    "glia/stability.csv": "4dae2f92ba290bdbb629410ff6148a64276169f1278ff51db7bd0d91edefc812",
    "plasma/hypotheses.csv": "cc9e6c7235801b57e6c3e500ac60bc3f9220d4d5baeabe11124875c298673cd8",
}
ARCHIVE = "sciadv.adg8148_data_file_s1.zip"
RAW = "7d94bfea7fef3d5511207d8dd04d02850c2c31d76c9eb4543deafcc14ca5cf65"
MOUSE = ["total", "radial", "immature", "mature"]
SCREEN = ["EdU", "Tuj1", "GFAP"]
GROUPS = ["untreated", "injured", "drug_only", "both"]
ROWS = [5, 13, 21, 29, 35, 43, 49]


def save(name, x, write):
    f = HERE / (name + ".csv")
    s = pd.DataFrame(x).to_csv(index=False, float_format="%.10g", lineterminator="\n")
    if write:
        f.write_text(s)
    elif not f.exists() or f.read_text() != s:
        raise ValueError("Changed " + name)
    print(name, len(x), flush=True)


def input_bytes(f, digest):
    b = f.read_bytes()
    if hashlib.sha256(b).hexdigest() != digest:
        raise ValueError(f)
    return b


def initial():
    for k, v in FILES.items():
        input_bytes(BASE / k, v)
    t = pd.read_csv(HERE.parent / "forecasts.csv").set_index("code")
    if len(t) != 217 or t.loc[CHEM, "key"] != KEY:
        raise ValueError("Mismatch in screen")
    r = pd.read_csv(HERE.parent / "replicates.csv")
    y = r.loc[r.code.eq(CHEM)]
    if len(y) != 3 or not y.passes.all():
        raise ValueError("Missing rat repeat")
    out = []
    for name in ["tau_atp", "direct", "minimum", "p38", "chem", "target", "mixed"]:
        a = t[name]
        out.append(
            {
                "measure": name,
                "value": a[CHEM],
                "rank_min": int(a.rank(ascending=False, method="min")[CHEM]),
                "rank_max": int(a.rank(ascending=False, method="max")[CHEM]),
                "n": int(a.count()),
            }
        )
    return out, y.rescue.median()


def exposure(folder):
    sys.path.insert(0, str(HUMAN))
    from inputs import parent
    from predict import aggregate, fit
    from registry import registry

    values, held = registry(folder)
    train = aggregate(values[values.reason.eq("train")])
    sample = (
        pd.read_csv(HERE.parent / "registry.csv")
        .set_index("code")
        .loc[[CHEM], ["key", "parent"]]
    )
    sample["parent"] = sample.parent.map(lambda x: parent(x)[1])
    if not (
        len(train) == 111
        and parent(sample.parent.iloc[0])[0] == sample.key.iloc[0] == KEY
        and KEY not in set(train.key) | set(held.key)
    ):
        raise ValueError("Brain overlap")
    pred = fit(train, sample).iloc[0]
    err = pd.read_csv(HUMAN / "by_drug.csv").ridge_error_log10
    if len(err) != 32 or err.min() < 0:
        raise ValueError("Historical human test")
    factor = 10 ** np.sort(err)[int(np.ceil(0.9 * len(err))) - 1]
    b = pd.read_csv(PLASMA / "hypotheses.csv").set_index("key").loc[KEY]
    if b.train_n != 1383 or KEY in set(pd.read_csv(PLASMA / "binding.csv").key):
        raise ValueError("Binding overlap")
    out = []
    for label, s, cols in [
        ("unbound_plasma", b, ["median", "nearest", "logp", "trees", "ridge"]),
        ("brain_ratio", pred, ["one", "median", "nearest", "ridge"]),
    ]:
        for k in cols:
            out.append(
                {
                    "key": KEY,
                    "quantity": label,
                    "model": k,
                    "estimate": s[k],
                    "training": s.train_n,
                    "nearest": s.nearest_key,
                    "similarity": s.max_tc,
                    "error_factor": factor
                    if label == "brain_ratio" and k == "ridge"
                    else np.nan,
                }
            )
    return out


def groups(folder):
    with zipfile.ZipFile(io.BytesIO(input_bytes(folder / ARCHIVE, RAW))) as z:
        raw = z.read("adg8148_Data_file_S1.xlsx")
    w = load_workbook(io.BytesIO(raw), read_only=True, data_only=True)
    try:
        sh = list(w["figure 7"].values)
    finally:
        w.close()
    for label, row, part in zip(MOUSE + SCREEN, ROWS, "IJKLFGG", strict=True):
        first = 9 if label in MOUSE else 2
        prefix = ["msCtrl-IgG", "msAQP4-IgG"] if first == 9 else ["PBS", "CHI3L1"]
        fields = [a + "+" + b for b in ["DMSO", "AZD1981"] for a in prefix]
        heads = list(sh[row - 2][first : first + 4])
        if heads != fields:
            raise ValueError("Column order " + label)
        block = np.array(
            [v[first : first + 4] for v in sh[row - 1 : row + 3]], dtype=float
        )
        if block.shape != (4, 4) or not np.isfinite(block).all():
            raise ValueError("Sample count")
        yield label, part, block


def exact(x, y):
    z = np.concatenate([x, y])
    obs = abs(x.mean() - y.mean())
    diffs = []
    for a in combinations(range(len(z)), len(x)):
        keep = np.isin(np.arange(len(z)), a)
        diffs.append(abs(z[keep].mean() - z[~keep].mean()))
    return np.mean(np.array(diffs) >= obs - 1e-10)


def holm(p):
    values = np.asarray(p)
    order = values.argsort()
    acc = np.maximum.accumulate(values[order] * (len(p) - np.arange(len(p))))
    return np.minimum(1, acc[order.argsort()])


def contrast(m):
    a, b, c, d = m
    gap = a - b
    return {
        "injury_gap": gap,
        "under_challenge": d - b,
        "unchallenged": c - a,
        "interaction": (d - b) - (c - a),
        "fraction": (d - b) / gap if gap > 0 else np.nan,
    }


def analyze(x):
    m = x.mean(0)
    out = contrast(m)
    omit = []
    for k in range(4):
        for i in range(len(x)):
            z = m.copy()
            z[k] = np.delete(x[:, k], i).mean()
            omit.append(contrast(z))
    for key in ("under_challenge", "interaction", "fraction"):
        v = [r[key] for r in omit]
        out[key + "_min"] = min(v)
        out[key + "_max"] = max(v)
    return dict(
        zip(GROUPS, m, strict=True),
        **out,
        p_affected=exact(x[:, 1], x[:, 3]),
        p_control=exact(x[:, 0], x[:, 2]),
    )


def source(folder):
    rows = []
    for label, part, x in groups(folder):
        matches = [
            f"{a + 1}:{b + 1}"
            for a, b in combinations(range(4), 2)
            if np.array_equal(x[:, a], x[:, b])
        ]
        rows.append(
            dict(
                experiment="mouse" if label in MOUSE else "culture",
                endpoint=label,
                panel=part,
                n_per_arm=len(x),
                identical_columns="|".join(matches),
                **analyze(x),
            )
        )
    z = pd.DataFrame(rows)
    z.loc[z.endpoint.isin(MOUSE), "holm_affected"] = holm(
        z.loc[z.endpoint.isin(MOUSE), "p_affected"]
    )
    return z


def forecast(data, rat):
    x = data.set_index("endpoint").loc[MOUSE, "fraction"]
    if not np.isfinite(x).all():
        raise ValueError("No baseline gap")
    return pd.DataFrame(
        {
            "same_marker": x,
            "others": (x.sum() - x) / (len(x) - 1),
            "median": x.median(),
            "none": 0.0,
            "half": 0.5,
            "rat_neurons": rat,
        }
    ).reset_index()


def main(args):
    scores, rat = initial()
    bio = source(args.folder)
    held = forecast(bio, rat)
    pred = exposure(args.data)
    for k, t in [
        ("screen", scores),
        ("models", pred),
        ("immune", bio),
        ("forecast", held),
    ]:
        save(k, t, args.write)
    print(
        pd.DataFrame(pred)[
            ["quantity", "model", "estimate", "similarity", "error_factor"]
        ]
        .round(5)
        .to_string(index=False)
    )
    print(
        bio[
            [
                "endpoint",
                "fraction",
                "interaction",
                "fraction_min",
                "fraction_max",
                "p_affected",
                "holm_affected",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    p.add_argument("data", type=Path)
    p.add_argument("--write", action="store_true")
    main(p.parse_args())
