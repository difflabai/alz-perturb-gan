"""Compare signs against pre-existing airway and bone scores on the same proteins."""

import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from distance import parts
from lock import save
from proteins import panels
from source import MAIN, normalize, sheets

DIGEST = {
    "airway": "de835fe5bcdc8350de4b43e316857d96166eb637f43f4fab2ee3a7bc836aff55",
    "bone": "793dd89232c2e4d5399992e653d70c171e557161869ca65081255477d014e40d",
}


def references(folder, key):
    f = folder / "research/treatment/current_v17/recon_vectors.csv.gz"
    if hashlib.sha256(gzip.decompress(f.read_bytes())).hexdigest() != DIGEST[key]:
        raise ValueError("Unexpected reconstruction " + key)
    x = pd.read_csv(f, index_col="gene")
    return pd.DataFrame(
        {
            m: x.filter(regex="-" + m + "$").mean(1)
            for m in ["direct", "conditional", "separate", "empirical"]
        }
    )


def groups(x):
    c, a, l = parts(x)
    return a.mean(1) - c.mean(1), a.mean(1) - l.mean(1), c.mean(1) - x.X.to_numpy()


def scaled(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def delete(v, w):
    return (v @ w - v * w) / np.sqrt((v @ v - v * v) * (w @ w - w * w))


def diagnostics(x, v):
    d, r, b = groups(x)
    y = scaled(v)
    centered = scaled(v - v.mean())
    assert np.isfinite(centered).all()
    a, c, l = [x.filter(regex="^" + p).values for p in "ACL"]
    rest = np.column_stack([c, l])
    delta = y @ d
    red = y @ r
    movement = v @ r
    other = y @ b
    signs = (v @ a).min() > (v @ rest).max()
    winner = (v @ a - v[:, None] * a).min(1)
    loser = (v @ rest - v[:, None] * rest).max(1)
    den = np.sqrt(v @ v - v * v)
    return {
        "genes": len(v),
        "disease": y @ scaled(d),
        "reversal": y @ scaled(r),
        "separates": signs,
        "normalized_treatment": red / delta if delta > 0 else np.nan,
        "normalized_treated_control": other / delta if delta > 0 else np.nan,
        "treatment_minus_control": red - other,
        "control_as_large": other >= red,
        "disease_centered": centered @ scaled(d),
        "reversal_centered": centered @ scaled(r),
        "share_from_mean": (v.mean() * r.sum()) / movement
        if abs(movement) > 1e-12
        else np.nan,
        "worst_disease": delete(v, d).min(),
        "worst_reversal": delete(v, r).min(),
        "worst_gap": ((winner - loser) / den).min(),
    }


def stress(x, v, order):
    d, r, _ = groups(x)
    y = scaled(v)
    truth = y @ scaled(d)
    restore = y @ scaled(r)
    achieve = np.zeros(4)
    rng = np.random.default_rng(121260)
    q = np.column_stack([scaled(d), scaled(r), x[MAIN].values])
    for _ in range(100):
        labels = np.empty((100, len(x)), dtype=int)
        for ix in np.array_split(order, 10):
            labels[:, ix] = ix[rng.random((len(labels), len(ix))).argsort(axis=1)]
        pred = y[labels] @ q
        t = pred[:, 0] >= truth
        u = pred[:, 1] >= restore
        both = pred[:, 5:8].min(1) > np.column_stack([pred[:, 2:5], pred[:, 8:11]]).max(
            1
        )
        achieve += [t.sum(), u.sum(), (t & u).sum(), both.sum()]
    return {
        "genes": len(v),
        "trials": 10000,
        "disease_ge": achieve[0],
        "reversal_ge": achieve[1],
        "joint_ge": achieve[2],
        "separates": achieve[3],
    }


def run(folder, air, bone):
    ws = {
        "neuron": panels()["expanded"],
        "airway": references(air, "airway"),
        "bone": references(bone, "bone"),
    }
    key, (raw, _counts) = next(sheets(folder))
    assert key == "5AA"
    g = raw.index[raw.X.gt(0)]
    for frame in ws.values():
        assert frame.index.is_unique
        g = g.intersection(frame.index)
    rows = []
    comparison = []
    shuffled = []
    for k in ("median", "quantile"):
        all_x = normalize(raw.loc[raw.X.gt(0)], k)
        for panel in ["all", "exclude_seen"]:
            use = g if panel == "all" else g.drop(["MAPT", "HSPB1"])
            x = all_x.loc[use]
            assert x.shape == (len(use), 10) and np.isfinite(x).all().all()
            meta = {"normalization": k, "panel": panel}
            for tissue, table in ws.items():
                for name, v in table.loc[use].items():
                    rows.append(
                        {
                            **meta,
                            "tissue": tissue,
                            "method": name,
                            **diagnostics(x, v.to_numpy()),
                        }
                    )
                    if tissue == "neuron" and name == "direct" and panel == "all":
                        order = np.argsort(
                            np.log2(raw.loc[use, ["C1", "C2", "C3"]]).mean(1).values,
                            kind="stable",
                        )
                        shuffled.append({**meta, **stress(x, v.to_numpy(), order)})
    all_results = pd.DataFrame(rows)
    for (k, p, m), block in all_results.groupby(["normalization", "panel", "method"]):
        a = block.set_index("tissue")
        neuron = a.loc["neuron"]
        other = a.drop("neuron")
        comparison.append(
            {
                "normalization": k,
                "panel": p,
                "method": m,
                "disease_lead": neuron.disease - other.disease.max(),
                "reversal_lead": neuron.reversal - other.reversal.max(),
                "more_change_than_control": not neuron.control_as_large,
                "specificity_check": neuron.reversal > other.reversal.max()
                and not neuron.control_as_large,
            }
        )
    return {
        "specificity": all_results,
        "specificity_checks": pd.DataFrame(comparison),
        "shuffle": pd.DataFrame(shuffled),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for arg in ["folder", "air", "bone"]:
        p.add_argument(arg, type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    data = run(args.folder, args.air, args.bone)
    for file, t in data.items():
        save(file + ".csv", t, args.write)
    print(
        data["specificity"]
        .query("method=='direct' and panel=='all'")
        .round(3)
        .to_string(index=False)
    )
    print(data["shuffle"].to_string(index=False))
