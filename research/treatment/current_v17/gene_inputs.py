"""Pin the shared gene universe, vehicle controls, interventions and prompt hashes."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import context_data as cd
import neural_context as nc
from context_data import HERE, ROOT, publish, read, stamp

if nc.cd is not cd:
    raise ImportError("Context import")
from generate import PREAMBLE, ranked

import treated_levels as tl

OUT = HERE / "predicted"
SCALE = 1543
BRAIN = ["reference", "direct", "projected", "generated"]
NEW = BRAIN + ["vehicle", "vehicle_direct", "vehicle_projected", "vehicle_generated"]
STATES = NEW + ["original_" + x for x in BRAIN]
SAMPLED = BRAIN + ["vehicle"]
LEVELS = (1, 10)
PLATES = ("DGE1", "DGE2")
FAST = ["+", "-", " +", " -"]
SNAPSHOT = cd.REVISION
SOURCE = "5ddd4c65270dcc42a909d7b412bc257d0bf9d345"


def subset():
    drugs = read(nc.NQ / "drugs.csv")
    avail = read(HERE / "treated/neural_pairs.csv")
    keep = avail[
        avail.comparison.eq("common") & avail.eligible & avail.inchikey.ne("")
    ].copy()
    keep = keep.sort_values(["plate", "inchikey"]).drop_duplicates("inchikey")
    if keep[["low_n", "high_n"]].min().min() < 3:
        raise ValueError("Not enough retained wells")
    pick = keep[["plate", "drug", "inchikey", "low_n", "high_n"]].rename(
        columns={"drug": "name", "inchikey": "key"}
    )
    z = pick.merge(drugs, on=["name", "key"], validate="1:1")
    if (
        z.plate.value_counts().to_dict() != {"DGE1": 21, "DGE2": 36}
        or z.family.nunique() != 52
        or not z.id.is_unique
        or not z.key.is_unique
    ):
        raise ValueError("Changes to eligible compounds")
    return z.sort_values(["plate", "key"]).reset_index(drop=True)


def raw_vehicle(counts, dictionary):
    if (
        tl.archive.digest(counts) != tl.archive.RAW
        or stamp(dictionary)
        != "806c55f9a3527fe220c9d99846677181534529f1231c76e97c015eaa51b96eed"
    ):
        raise ValueError("Different measurement archive")
    h = pd.read_csv(dictionary, sep="\t", dtype=str, keep_default_na=False)
    a = h[h.status.eq("Approved") & h.ensembl_gene_id.ne("")]
    n = a[
        ~a.duplicated("ensembl_gene_id", keep=False)
        & a.locus_group.eq("protein-coding gene")
    ]
    names = n.set_index("ensembl_gene_id").symbol.str.upper()
    if not names.is_unique:
        raise ValueError("Ambiguous gene map")
    x = read(nc.LAB / "coverage.csv")
    controls = x[(x.reason == "retained") & (x.drug == "dmso")]
    if (
        controls.plate.value_counts().to_dict() != {"DGE1": 11, "DGE2": 12}
        or not controls.well.is_unique
    ):
        raise ValueError("Control map changed")
    keep = []
    symbols = set()
    for block in pd.read_csv(
        counts,
        sep="\t",
        chunksize=200000,
        dtype={"gene_id": "category", "sample_name": "category"},
    ):
        # Only gene identifiers and CONTROL measurements enter prompt construction.
        symbols.update(v.split(".")[0] for v in block.gene_id.cat.categories)
        u = block[block.sample_name.isin(controls.well)].copy()
        u["sample_name"] = u.sample_name.astype(object)
        u["gene_id"] = u.gene_id.astype(object).str.split(".", regex=False).str[0]
        keep.append(u)
    t = (
        pd.concat(keep)
        .pivot(index="sample_name", columns="gene_id", values="count")
        .reindex(controls.well)
        .fillna(0)
    )
    np.testing.assert_array_equal(t.sum(1), controls.total)
    pooled = t.groupby(controls.plate.to_numpy()).sum().T
    g = names[names.index.isin(symbols)]
    return g, pooled.reindex(g.index, fill_value=0).set_axis(g)


def scale(x):
    if x.min() < 0 or not np.isfinite(x).all() or x.sum() <= 0:
        raise ValueError("Expected nonnegative counts")
    return np.log1p(x * SCALE / x.sum())


def profiles(model, counts, dictionary):
    if model.name != SNAPSHOT:
        raise ValueError("Revision")
    v = json.loads((model / "controls_sample.json").read_text())["tahoe"]
    totals = [np.expm1(np.asarray(u["expression"])).sum() for u in v["cells"]]
    if len(totals) != 100:
        raise ValueError("Unexpected number of model controls")
    np.testing.assert_allclose(totals, SCALE, atol=0.003, rtol=0)
    shifted = pd.Series(
        json.loads((model / "decoders/tahoe/mean_delta_global.json").read_text())
    )
    if not (shifted.index.str.upper() == shifted.index).all() or len(shifted) != 19720:
        raise ValueError("Unexpected shift")
    old = read(cd.OUT / "profiles.csv.gz").set_index("gene", verify_integrity=True)
    y = old.rename(index=str.upper)
    if not y.index.is_unique:
        raise ValueError("Duplicate profile symbols")
    genes, pool = raw_vehicle(counts, dictionary)
    u = genes[genes.isin(shifted.index) & genes.isin(y.index)].sort_values()
    if len(u) < 14000:
        raise ValueError("Insufficient coverage")
    data = y.loc[u].copy()
    for k in BRAIN:
        data[k] = scale(np.expm1(data[k]))
    for plate in PLATES:
        data[plate] = scale(pool.loc[u, plate])
        for k in BRAIN[1:]:
            x = (data[plate] + data[k] - data.reference).clip(lower=0)
            data[plate + "_" + k] = scale(np.expm1(x))
    np.testing.assert_allclose(np.expm1(data).sum(), SCALE, rtol=1e-10)
    data.insert(0, "ensembl_id", u.index)
    data.insert(1, "mean_delta", shifted.loc[data.index])
    return data.rename_axis("gene").reset_index()


def text(name, structure, level, src, baseline):
    return (
        f"<bos><|turn>user\n{PREAMBLE}\n\nDrug name: {name}\nDrug SMILES: {structure}\n"
        f"Concentration: {level:g} uM\n\nSource: {src}\n\nMean Global prediction: {baseline}\n"
        "Target: <turn|>\n<|turn>model\n"
    )


def prompts(model, drugs, data):
    panel = data.set_index("gene")
    shift = pd.Series(
        json.loads((model / "decoders/tahoe/mean_delta_global.json").read_text())
    )
    old = read(cd.OUT / "profiles.csv.gz").set_index("gene")
    old = old.loc[old.index.intersection(shift.index)]
    archive = read(nc.NQ / "prompts.csv").set_index(["state", "key", "um"]).prompt_hash
    for state in STATES:
        for plate in PLATES if state.startswith("vehicle") else ("both",):
            original = state.startswith("original_")
            tag = state.removeprefix("original_").replace("vehicle", plate)
            eligible = drugs[drugs.plate == plate] if plate != "both" else drugs
            col = old[tag] if original else panel[tag]
            source = ranked(col)
            baseline = ranked((col + shift.loc[col.index]).clip(lower=0))
            if min(len(source.split()), len(baseline.split())) != 1000:
                raise ValueError("Incomplete prompt")
            for um in LEVELS:
                rows = [
                    (r.key, r.name, r.smiles, um, r.plate)
                    for r in eligible.itertuples()
                ]
                if um == 1:
                    rows.append(("blank", "none", "", 0, plate))
                for key, name, smiles, level, p in rows:
                    string = text(name, smiles, level, source, baseline)
                    digest = nc.cf.digest(string)
                    if original and archive.loc[tag, key, um] != digest:
                        raise ValueError("Original prompt drift")
                    yield (
                        {
                            "state": state,
                            "plate": p,
                            "key": key,
                            "um": level,
                            "prompt_hash": digest,
                        },
                        string,
                    )


def receipt(model):
    files = [
        HERE / "PREDICTION_PLAN.md",
        HERE / "gene_inputs.py",
        ROOT / "generate.py",
        nc.NQ / "prompts.csv",
        nc.NQ / "drugs.csv",
        nc.LAB / "coverage.csv",
        cd.OUT / "profiles.csv.gz",
        cd.OUT / "profiles.json",
        HERE / "treated/neural_pairs.csv",
        OUT / "inputs.csv",
        OUT / "genes.csv.gz",
        OUT / "compounds.csv",
    ]
    return {
        "files": {str(x.relative_to(ROOT)): stamp(x) for x in files},
        "model": {
            k: stamp(model / k)
            for k in (
                "decoders/tahoe/mean_delta_global.json",
                "controls_sample.json",
                "tokenizer.json",
                "generation_config.json",
                "model.safetensors.index.json",
                "config.json",
            )
        },
        "plan": SOURCE,
        "revision": SNAPSHOT,
        "scale": SCALE,
    }


def load(model):
    if model.name != SNAPSHOT or json.loads(
        (OUT / "inputs.json").read_text()
    ) != receipt(model):
        raise ValueError("Changed prompt lock")
    data = read(OUT / "genes.csv.gz")
    pairs = list(prompts(model, read(OUT / "compounds.csv"), data))
    frame = pd.DataFrame(r for r, _ in pairs)
    if not frame.equals(read(OUT / "inputs.csv")):
        raise ValueError("Prompt digest mismatch")
    return data, frame, [t for _, t in pairs]


def run(model, counts, dictionary, check):
    cd.configuration()
    cd.frozen()
    nc.load()
    roster = subset()
    a = profiles(model, counts, dictionary)
    index = pd.DataFrame(r for r, _ in prompts(model, roster, a))
    if (
        index.duplicated(["state", "plate", "key", "um"]).any()
        or len(index) != 12 * 114 + 16
    ):
        raise ValueError("Prompt coverage")
    for name, t in [
        ("compounds.csv", roster),
        ("genes.csv.gz", a),
        ("inputs.csv", index),
        ("inputs.json", receipt),
    ]:
        publish(OUT / name, t(model) if callable(t) else t, check)
    load(model)
    print(
        len(roster),
        "drugs",
        len(a),
        "genes",
        len(index),
        "rows",
        index.prompt_hash.nunique(),
        "distinct",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("snapshot", "counts", "dictionary"):
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    run(args.snapshot, args.counts, args.dictionary, args.check)
