"""Compare frozen Alzheimer’s directions and compound changes with 3D protein measurements."""

import argparse
import gzip
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

from distance import KINDS, global_change, parts, treated_control
from lock import MODELS, save, scores
from source import MAIN, normalize, sheets

SHA = "5f86deef19fc13317490fc0c881da3135bb30ebd867d9a309aacdfacafd82769"


def panels():
    matched, full = scores()
    save("frozen.csv", matched.reset_index(), False)
    p = MODELS / "recon_vectors.csv.gz"
    if hashlib.sha256(gzip.decompress(p.read_bytes())).hexdigest() != SHA:
        raise ValueError("Model outputs changed")
    y = pd.read_csv(p, index_col="gene")
    wider = pd.DataFrame({m: y.filter(regex=f"-{m}$").mean(axis=1) for m in matched})
    np.testing.assert_allclose(
        wider.direct, full.reindex(wider.index), rtol=1e-8, atol=1e-9
    )
    return {
        "original": matched,
        "expanded": wider,
        "without_known": wider.drop(["MAPT", "HSPB1"]),
    }


def cosine(a, b):
    return (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))


def score(x, w):
    g = x.index.intersection(w.index)
    z = x.loc[g]
    c, a, l = parts(z)
    healthy_reference = a.mean(1) - c.mean(1)
    response = a.mean(1) - l.mean(1)
    rows = []
    for name, y in w.loc[g].items():
        v = y.to_numpy()
        v = v / np.linalg.norm(v)
        dd = cosine(v, healthy_reference)
        dr = cosine(v, response)
        ranking = v @ a
        cc = v @ c
        ll = v @ l
        ok = min(dd, dr) > 0 and min(ranking) > max(cc) and min(ranking) > max(ll)
        rows.append(
            {
                "method": name,
                "genes": len(g),
                "disease": dd,
                "reversal": dr,
                "disease_pairs": (ranking[:, None] > cc).mean(),
                "reversal_pairs": (ranking[:, None] > ll).mean(),
                "separates": ok,
                **dict(zip(z.columns, v @ z.to_numpy(), strict=True)),
            }
        )
    res = pd.DataFrame(rows)
    bench = res[res.method.isin(["direct", "empirical"])]
    better = (res.disease > bench.disease.max()) & (res.reversal > bench.reversal.max())
    res["ahead"] = better
    res["passes"] = (
        (res.genes >= 20)
        & res.separates
        & (better | res.method.isin(["direct", "empirical"]))
    )
    return res


def comparison(z, raw, kind):
    rows = []
    for omit in ["none", *MAIN]:
        x = raw[MAIN] if omit == "none" else raw[MAIN].drop(columns=omit)
        y = normalize(x, kind)
        for panel, w in z.items():
            rows.append(score(y, w).assign(panel=panel, omit=omit))
    return pd.concat(rows, ignore_index=True)


def run(folder):
    data = panels()
    tab = {
        k: []
        for k in (
            "filters",
            "distance",
            "randomization",
            "omissions",
            "targets",
            "single_control",
            "directions",
        )
    }
    for length, (x, meta) in sheets(folder):
        tab["filters"].append(pd.DataFrame([{"panel": length, **meta}]))
        for mode in KINDS:
            total, ref, omit = global_change(x, mode)
            check, target = treated_control(x, mode)
            directed = comparison(data, x, mode)
            for k, table in [
                ("distance", pd.DataFrame([total])),
                ("randomization", ref),
                ("omissions", omit),
                ("targets", target),
                ("single_control", pd.DataFrame([check])),
                ("directions", directed),
            ]:
                tab[k].append(table.assign(peptide=length, normalization=mode))
    output = {k: pd.concat(t, ignore_index=True) for k, t in tab.items()}
    d = output["directions"]
    main = d[d.normalization.ne("log")]
    output["direction_checks"] = (
        main.groupby(["panel", "method"], sort=False)
        .agg(
            checks=("passes", "size"),
            common=("genes", "min"),
            worst_disease=("disease", "min"),
            worst_reversal=("reversal", "min"),
            all_ordered=("separates", "all"),
            all_ahead=("ahead", "all"),
            eligible=("passes", "all"),
        )
        .reset_index()
    )
    assert len(d) == 2 * 3 * 10 * 3 * 4
    output["directions"] = d[d.omit == "none"]
    output["direction_omit"] = d[d.omit != "none"].drop(columns=MAIN)
    dist = output["distance"]
    primary = dist[dist.normalization.ne("log")]
    assert len(primary) == 4
    output["global_check"] = pd.DataFrame(
        [
            {
                "comparisons": len(primary),
                "passed": primary.passes.sum(),
                "global_comparator": primary.passes.all(),
            }
        ]
    )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("--write", action="store_true")
    args = p.parse_args()
    result = run(args.folder)
    for name, table in result.items():
        save(name + ".csv", table, args.write)
    print(
        result["distance"][
            [
                "peptide",
                "normalization",
                "reduction",
                "ordinary_reduction",
                "reference_rank",
                "min_change",
                "passes",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    print(
        result["directions"]
        .query("peptide=='5AA' and normalization=='median'")[
            [
                "panel",
                "method",
                "genes",
                "disease",
                "reversal",
                "disease_pairs",
                "reversal_pairs",
                "passes",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
