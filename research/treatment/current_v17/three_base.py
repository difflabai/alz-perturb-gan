"""Match parent structures across three public cell screens using metadata only."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components

HERE = Path(__file__).resolve().parent
P = HERE / "three"
L, B, N = [
    Path(os.environ[k]).resolve() / "research/treatment"
    for k in ["LUNG", "BONE", "NEURON"]
]
D = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
if HERE.parent != {"copd": L, "osteo": B, "alz": N}[D]:
    raise ValueError("Confirm checkouts")
STUDY = {"copd": "air", "osteo": "bone", "alz": "neuron"}[D]
ALL = ["air", "bone", "neuron"]
AMOUNT = {"air": 5.0, "bone": 2.5, "neuron": 5.0}
FILES = {
    "air": L / "second_donor/compounds.csv",
    "bone": B / "current_v17/osteoblasts/parents.csv",
    "neuron": N / "wider_tests/compounds.csv",
    "air_links": L / "second_donor/identity.csv",
    "earlier_air": L / "wider_tests/compounds.csv",
    "earlier_panel": B / "current_v17/transfer/shared.csv",
    "neuron_links": N / "wider_tests/identity.csv",
}
PLAN = {
    "alz": "c669ab5c7559f3e96cdf45e72c9761141db1aeaa",
    "osteo": "e1be22c4a210a037b4946eff8156bffebf4b76d4",
    "copd": "a043dd8c026ec52637d76081aa421e219428d102",
}


def table(p, **kw):
    return pd.read_csv(
        P / p, na_values=[""], keep_default_na=False, float_precision="round_trip", **kw
    )


def stamp(p):
    with p.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def save(p, value, check):
    import gzip

    dest = P / p
    if isinstance(value, pd.DataFrame):
        b = value.to_csv(
            index=False, float_format="%.17g", lineterminator="\n"
        ).encode()
    else:
        b = (
            json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"
        ).encode()
    if dest.suffix == ".gz":
        b = gzip.compress(b, mtime=0)
    if check:
        if dest.read_bytes() != b:
            raise ValueError("Changed " + str(p))
    else:
        dest.parent.mkdir(exist_ok=True, parents=True)
        dest.write_bytes(b)


def structural(variants):
    # Keep every distinct structural representation to avoid breaking indirect links.
    v = (
        variants[["key", "smiles"]]
        .drop_duplicates()
        .sort_values(["key", "smiles"], ignore_index=True)
    )
    mol = [Chem.MolFromSmiles(a) for a in v.smiles]
    if (
        any(m is None for m in mol)
        or [Chem.MolToInchiKey(m) for m in mol] != v.key.tolist()
    ):
        raise ValueError("InChIKey mismatch")
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "three_family", L / "morphology/kernels.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    fg = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=False
    )
    fp = [fg.GetFingerprint(m) for m in mol]
    sim = np.array([DataStructs.BulkTanimotoSimilarity(q, fp) for q in fp])
    chem = mod.families(v.key.to_numpy(), sim, [mod.scaffold(m) for m in mol])
    enum = rdMolStandardize.TautomerEnumerator()
    with rdBase.BlockLogs():
        form = [
            Chem.MolToSmiles(enum.Canonicalize(m), isomericSmiles=False) for m in mol
        ]
    edges = []
    for values in (chem, form):
        seen = {}
        for i, k in enumerate(values):
            edges.append((i, seen.setdefault(k, i)))
    i, j = zip(*edges, strict=True)
    a = csr_matrix((np.ones(len(i)), (i, j)), shape=(len(v), len(v)))
    n, g = connected_components(a, directed=False)
    v["family"] = v.key.str[:14].groupby(g).transform("min")
    if not v.groupby("key").family.nunique().eq(1).all() or v.family.nunique() != n:
        raise ValueError("Family link broken")
    return v.drop_duplicates("key").set_index("key").family


def assign(t):
    if (
        t.family.isna().any()
        or not t.key.is_monotonic_increasing
        or not t.key.is_unique
    ):
        raise ValueError("Missing or repeated structure")
    ids = t.family.unique()
    priority = sorted(
        ids,
        key=lambda q: hashlib.sha256(
            ("three-screens-20261220|" + q).encode()
        ).hexdigest(),
    )
    order = {v: i for i, v in enumerate(priority)}
    sizes = (
        t.family.value_counts()
        .reindex(priority)
        .sort_values(ascending=False, kind="stable")
    )
    load = np.zeros(4, int)
    groups = {}
    if sizes.iloc[0] != 204 or len(sizes) != 345:
        raise ValueError("Family graph changed")
    reserved = [sizes.index[0], *sizes.index[sizes == 1][:32]]
    for k in reserved:
        groups[k] = 0
        load[0] += sizes[k]
    for k, n in sizes.items():
        if k in groups:
            continue
        j = load.argmin()
        groups[k] = j
        load[j] += n
    if list(load) != [236, 180, 179, 179] or min(pd.Series(groups).value_counts()) < 33:
        raise ValueError("Grouping changed")
    if min(load) < 5:
        raise ValueError("Empty evaluation group")
    return t.assign(fold=t.family.map(groups), order=t.family.map(order))


def inputs():
    a, b, n = [table(FILES[k]) for k in ALL]
    if list(map(len, [a, b, n])) != [913, 1414, 1516]:
        raise ValueError("Different registries")
    for t, k in zip([a, b, n], ALL, strict=True):
        if (
            not t.key.is_unique
            or not t.um.eq(AMOUNT[k]).all()
            or t[["key", "name", "smiles"]].isna().any().any()
        ):
            raise ValueError("Incomplete source " + k)
    old = table(FILES["earlier_air"])
    links = table(FILES["air_links"])
    q = links[links.used].set_index("key", verify_integrity=True)
    ai = links[links.earlier].set_index("earlier_key", verify_integrity=True)
    if not set(old.key) == set(ai.index) or not set(a.key) == set(q.index):
        raise ValueError("Airway decisions changed")
    np.testing.assert_array_equal(q.loc[a.key, "name"], a.label)
    np.testing.assert_array_equal(a.two_sources, q.loc[a.key, "two_sources"])
    full = pd.concat([t[["key", "smiles"]] for t in [a, b, n]], ignore_index=True)
    families = structural(full)
    coverage = pd.DataFrame({"key": sorted(set(full.key) | set(old.key))})
    for k, w in zip(ALL, [a, b, n], strict=True):
        coverage[k] = coverage.key.isin(w.key)
    coverage["shared"] = coverage[ALL].all(axis=1)
    coverage["old_air"] = coverage.key.isin(old.key)
    coverage["earlier_air_decision"] = coverage.key.map(ai.reason)
    coverage["previous_three"] = coverage.key.isin(
        table(FILES["earlier_panel"], usecols=["key"]).key
    )
    coverage["previous_bone"] = coverage.key.isin(b.loc[b.status.eq("new"), "key"])
    coverage["small_intersection"] = (
        coverage.old_air & coverage.previous_bone & coverage.neuron
    )
    coverage["family"] = coverage.key.map(families)
    if (
        not coverage.previous_three.eq(coverage.shared & coverage.previous_bone).all()
        or coverage.previous_three.sum() != 587
        or coverage.small_intersection.sum() != 441
        or coverage.shared.sum() != 774
    ):
        raise ValueError("Coverage changed")
    x = coverage.loc[coverage.shared].reset_index(drop=True)
    for k, w in zip(ALL, [a, b, n], strict=True):
        for col in ["name", "smiles"]:
            x[k + "_" + col] = x.key.map(w.set_index("key")[col])
    x["name"] = x.air_name
    x["smiles"] = x.air_smiles
    x["entry"] = x.key.map(a.set_index("key").label)
    x["air_strict"] = x.key.map(q.two_sources)
    x["bone_strict"] = x.key.map(b.set_index("key").unchanged)
    x["neuron_strict"] = x.key.map(
        table(FILES["neuron_links"]).set_index("key", verify_integrity=True).strict
    )
    cols = [k + "_strict" for k in ALL]
    if (
        x[cols].isna().any().any()
        or x.name.str.contains("[\\r\\n]").any()
        or x.entry.duplicated().any()
    ):
        raise ValueError("Identity ambiguity")
    x["strict"] = x[cols].all(axis=1)
    return coverage, assign(x)


def receipt():
    return {
        "study": D,
        "plan": PLAN[D],
        "chemistry": stamp(L / "morphology/kernels.py"),
        "source": {k: stamp(v) for k, v in FILES.items()},
        "files": {
            p.name: stamp(p)
            for p in [
                HERE / "THREE_PLAN.md",
                HERE / "three_base.py",
                P / "keys.csv",
                P / "coverage.csv",
            ]
        },
    }


def frozen():
    if json.loads((P / "inputs.json").read_text()) != receipt():
        raise ValueError("Inputs changed")
    x = table("keys.csv")
    pd.testing.assert_frame_equal(x, assign(x), check_exact=True)
    return x


def run(check):
    cover, x = inputs()
    save("coverage.csv", cover, check)
    save("keys.csv", x, check)
    save("inputs.json", receipt(), check)
    frozen()
    print(
        D,
        len(x),
        x.family.nunique(),
        x.strict.sum(),
        x.small_intersection.sum(),
        x.groupby("fold").size().tolist(),
        flush=True,
    )


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))
