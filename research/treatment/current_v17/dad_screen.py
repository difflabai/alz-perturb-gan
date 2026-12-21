"""Compare the same six compounds and common concentration before reading DAD results."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import comparators_rank as cr
    import dad_data as data
    from dad_data import HERE, OUT, publish, read, stamp
require_local(data, cr, cr.r, cr.inf)
R = cr.r
IDENT = {
    "CHEMBL502": "donepezil",
    "CHEMBL659": "galantamine",
    "CHEMBL636": "rivastigmine",
    "CHEMBL121": "rosiglitazone",
    "CHEMBL2103880": "SAM531",
    "CHEMBL4650301": "valiltramiprosate",
}
THREE = ["CHEMBL502", "CHEMBL659", "CHEMBL636"]
STATES = ["generated", "direct", "projected"]
MODELS = ["balanced_" + k for k in STATES]
LOCK = OUT / "screen.json"


def load():
    query = read(OUT / "query.csv")
    q = query[["key", "drug"]].drop_duplicates()
    t = read(HERE / "notation" / "panel.csv")
    t = t[t.version == "original"]
    more = read(HERE / "comparators" / "panel.csv")
    fixed = more[more.key == "CHEMBL502"]
    compounds = pd.concat(
        [
            fixed[["key", "um", "inchikey"]],
            t.rename(columns={"parent": "key"})[["key", "um", "inchikey"]],
        ]
    )
    x = q.merge(compounds, on="key", validate="1:1")
    if (
        not x.um.eq(1).all()
        or x.inchikey.nunique() != 6
        or x.set_index("key").drug.to_dict() != IDENT
        or set(q.key) - set(IDENT) != {"CHEMBL1743058", "CHEMBL2108576"}
    ):
        raise ValueError("Check eligible molecules")
    return x


def models(x):
    cr.prep.frozen()
    old, _ = R.frozen()
    keys, t, values = R.f.frozen()
    extra, u, controls = cr.inf.frozen()
    if keys[0] != "blank" or extra[0] != "blank" or set(t.gene) != set(u.gene):
        raise ValueError("Missing control")
    pd.testing.assert_frame_equal(u, t, check_exact=True)
    for state in values:
        np.testing.assert_array_equal(values[state][0], controls[state][0])
    a = R.scores(keys, t, values)
    b = R.scores(extra, u, controls)
    chosen = b[b.parent == "CHEMBL502"]
    prev = read(cr.P / "arms.csv")
    np.testing.assert_allclose(
        chosen[MODELS],
        prev[prev.parent == "CHEMBL502"][MODELS].astype(float),
        rtol=0,
        atol=1e-14,
    )
    for name in MODELS:
        before = old[(old.panel == "daily") & (old.method == name)]
        np.testing.assert_allclose(
            a.set_index("parent").loc[before.parent, name],
            before.score.astype(float),
            atol=1e-14,
            rtol=0,
        )
    raw = pd.concat([a, chosen])[["parent", *MODELS]].rename(columns={"parent": "key"})
    out = x.merge(raw, on="key", validate="1:1")
    if len(out) != 6:
        raise ValueError("Missing screen")
    return out


def compare(x):
    tables = []
    for key in ["all", "existing"]:
        subset = x if key == "all" else x[x.key.isin(THREE)]
        for method in [*MODELS, "name"]:
            b = subset.copy()
            if method == "name":
                b = b.sort_values("drug", key=lambda v: v.str.lower())
            else:
                b = b.sort_values([method, "key"], ascending=[False, True])
            ranked = b[["key", "drug", "inchikey", "um"]].assign(
                pool=key,
                method=method,
                rank=np.arange(1, len(b) + 1),
                score="" if method == "name" else b[method],
            )
            tables.append(ranked.assign(chosen=ranked["rank"].eq(1)))
    return pd.concat(tables, ignore_index=True)


def receipt():
    files = [
        OUT / "selection.json",
        OUT / "screen.csv",
        HERE / "dad_screen.py",
        HERE / "notation" / "panel.csv",
        cr.P / "arms.csv",
        cr.P / "predictions.json",
        R.f.P / "receipts.json",
        R.f.P / "lock.json",
        HERE / "comparators_rank.py",
        HERE / "second_gene_rank.py",
    ]
    return {str(k.relative_to(HERE)): stamp(k) for k in files}


def run(check):
    t = compare(models(load()))
    publish(OUT / "screen.csv", t, check)
    publish(LOCK, receipt(), check)
    print(t[t.chosen][["pool", "method", "drug"]].to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
