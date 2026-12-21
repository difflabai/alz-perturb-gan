"""Compare actual drug RNA to tissue through the three frozen inverse networks.

Internal directions are signed by subtracting the response to the opposite change.
Compute each projection without consulting the network's drug vocabulary.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn import functional as F

from iteration_scope import local_imports, require_local

with local_imports():
    import inverse_model as net
    import inverse_rank as before
    import inverse_tissue as tissue
    from calibration_core import HERE, ROOT, D, digest, emit, read, stamp, unit
require_local(net, tissue, before)

P = HERE / "expanded"
SOURCE = ROOT / "wider_tests/vectors.csv.gz"
DATA = P / "directions.csv.gz"
INFO = P / "inference.json"
INPUTS = net.P / "inputs.json"
PLAN = {
    "alz": "f144db119f2f20faf87e8bf232df327ff8769877",
    "osteo": "0c5d9410f7bb5875ff1cb99a88a9079ae10e48f7",
    "copd": "fb5e2d534671a37820ed3c109cf0cda629d78e10",
}[D]
SEED = 21122026
VIEW = "formation" if D == "osteo" else "tissue"
LEVELS = ["first", "second", "output"]
MODES = tissue.MODES
COUNTS = {"copd": 588, "osteo": 89, "alz": 1086}


def shared(genes, landmarks):
    names = net.symbols(genes)
    return np.isin(landmarks, names[(names != "") & ~names.duplicated(keep=False)])


def prepared(frame, landmarks, verified):
    z = frame[MODES].to_numpy(float).T
    m, info = net.ordered(
        np.vstack([-z, z, np.zeros_like(z[:1])]), frame.index, landmarks
    )
    mask = shared(frame.index, landmarks)
    n = len(MODES)
    if info != verified or info["matched"] != mask.sum() or np.any(m[-1]):
        raise ValueError("Changed landmark conversion")
    np.testing.assert_array_equal(m[:n], -m[n : 2 * n])
    return m[:n], mask


def profile_rows(z, landmarks):
    if not z.index.is_unique or len(z.columns) != 978 or not z.columns.is_unique:
        raise ValueError("Duplicate RNA or wrong panel")
    # Two symbols in the 978-gene panel are newer than the model vocabulary.
    # https://www.ncbi.nlm.nih.gov/gene/388650 and /27109, HGNC:32213 and HGNC:18799
    aliases = {"DIPK1A": "FAM69A", "DMAC2L": "ATP5S"}
    if set(z.columns) - set(landmarks) != set(aliases) or set(landmarks) - set(
        z.columns
    ) != set(aliases.values()):
        raise ValueError("Unrecognized landmark symbols")
    z = z.rename(columns=aliases)
    x, audit = net.ordered(z.to_numpy(float), z.columns, landmarks)
    if audit["matched"] != 978 or audit["unresolved"]:
        raise ValueError("Unmatched measured landmarks")
    audit["renamed"] = aliases
    return x, audit


def hidden(w, x):
    out = []
    for index in range(2):
        base = f"model.encoder.{index}."
        x = F.linear(x, w[base + "0.weight"], w[base + "0.bias"])
        block = base + "1.0."
        mean, var, scale, bias = (
            w[block + k] for k in ("running_mean", "running_var", "weight", "bias")
        )
        x = torch.relu(F.batch_norm(x, mean, var, scale, bias, training=False))
        out.append(x)
    out.append(F.linear(x, w["model.final_layer.weight"], w["model.final_layer.bias"]))
    return out


def signed(features):
    if features.ndim != 2 or features.shape[0] % 2:
        raise ValueError("A contrast requires a pair of rows")
    a, b = np.split(features, 2)
    return unit(a.astype(float) - b.astype(float))


def agreement(changes, rows, shared_genes, models):
    if len(models) != 3 or shared_genes.sum() < 489:
        raise ValueError("Incomplete measurements")
    permutation = np.random.default_rng(SEED).permutation(rows.shape[1])
    n = len(changes)
    m = len(rows)
    all_views = np.vstack((changes, rows, rows[:, permutation]))
    score = {"landmark": unit(rows[:, shared_genes]) @ unit(changes[:, shared_genes]).T}
    parts = {}
    with torch.inference_mode():
        for i, w in enumerate(models):
            gathered = {level: [] for level in LEVELS}
            for start in range(0, len(all_views), 128):
                a = all_views[start : start + 128]
                batch = torch.as_tensor(np.vstack((a, -a)), dtype=torch.float32)
                outs = hidden(w, batch)
                if not torch.equal(outs[-1], net.forward(w, batch)):
                    raise ValueError("Different network output")
                for level, y in zip(LEVELS, outs, strict=True):
                    gathered[level].append(signed(y.numpy()))
            for level, runs in gathered.items():
                directions = np.vstack(runs)
                actual = directions[n : n + m] @ directions[:n].T
                parts.setdefault(level, []).append(actual)
                if level == "second":
                    score[f"model{i + 1}"] = actual
                    parts.setdefault("shuffled", []).append(
                        directions[n + m :] @ directions[:n].T
                    )
    for level, scores in parts.items():
        score[level] = np.mean(scores, axis=0)
    return score, permutation


def receipt():
    files = [
        SOURCE,
        INPUTS,
        net.P / "lock.json",
        HERE / "EXPANDED_PLAN.md",
        HERE / "expanded_infer.py",
        HERE / "inverse_model.py",
        HERE / "inverse_tissue.py",
        DATA,
    ]
    return {
        "plan": PLAN,
        "weights": list(net.HASHES),
        "view": VIEW,
        "files": {str(f.relative_to(ROOT)): stamp(f) for f in files},
    }


def frozen():
    before.frozen()
    info = json.loads(INFO.read_bytes())
    if info["record"] != receipt():
        raise ValueError("Changed direction file")
    t = read(DATA).set_index("key", verify_integrity=True)
    columns = {
        f"{v}_{k}"
        for v in [*LEVELS, "shuffled", "landmark", "model1", "model2", "model3"]
        for k in MODES
    }
    if (
        len(t) != COUNTS[D]
        or set(t) != columns
        or not np.isfinite(t).all().all()
        or (t.abs() > 1 + 1e-9).any().any()
    ):
        raise ValueError("Wrong number or scale of drug projections")
    for k in MODES:
        np.testing.assert_allclose(
            t[f"second_{k}"],
            t[[f"model{j}_{k}" for j in (1, 2, 3)]].mean(axis=1),
            atol=1e-14,
            rtol=0,
        )
    return t


def run(folder, source, cache, check):
    before.frozen()
    model = net.Retrieval(folder)
    old = json.loads(INPUTS.read_bytes())[VIEW]
    df = next(t for name, t in tissue.all_views(source, cache) if name == VIEW)
    query, genes = prepared(df, model.genes, old)
    v = read(SOURCE)
    z = (
        v[v.pool.eq("near")]
        .drop(columns="pool")
        .set_index("key", verify_integrity=True)
    )
    x, audit = profile_rows(z, model.genes)
    pred, perm = agreement(query, x, genes, model.models)
    results = pd.DataFrame(
        {
            f"{level}_{k}": a[:, j]
            for level, a in pred.items()
            for j, k in enumerate(MODES)
        },
        index=z.index,
    )
    emit(DATA, results.reset_index(), check)
    emit(
        INFO,
        {
            "record": receipt(),
            "dose": "near",
            "common": int(genes.sum()),
            "network": old,
            "drug": audit,
            "seed": SEED,
            "permutation": digest(perm),
            "output_keys": int(z.index.isin(model.groups.index).sum()),
        },
        check,
    )
    print(D, len(frozen()), "measurements,", int(genes.sum()), "shared landmarks")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ("folder", "source", "cache"):
        p.add_argument(k, type=Path)
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
