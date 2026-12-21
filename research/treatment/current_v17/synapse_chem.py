"""Apply the saved tau model, then remove every target family and refit both chemical references."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import synapse_panel as prep
    from synapse_panel import HERE, ROOT, D, P, chem, publish, read, stamp
require_local(prep)
# These two original scripts use local absolute imports. Restore the caller's modules.
with local_imports(), patch.dict(sys.modules, {"structures": chem}):
    sys.path.insert(0, str(D))
    sys.modules.pop("train", None)
    sys.modules.pop("predict", None)
    import predict
    import train
if any(Path(m.__file__).parent != D for m in [train, predict]):
    raise ValueError("Unexpected source model")

TAU = D / "results/held_out_predictions.csv"
AMY = D / "amyloid_model/held_out.csv"
WEIGHTS = D / "results/network.npz"
DATA = [
    P / "panel.json",
    HERE / "synapse_chem.py",
    D / "structures.py",
    D / "train.py",
    D / "predict.py",
    TAU,
    AMY,
    WEIGHTS,
]
FILES = ["families.csv", "chemistry.csv", "training.csv"]
LEVELS = ["quarter", "half", "full"]
SIZES = [*LEVELS, "all_data"]
CHECK = P / "chemistry.json"


def groups(parents):
    x, sim, family, _ = chem.structure_groups(parents)

    def h(label):
        names = sorted(parents[i] for i in np.flatnonzero(family == label))
        return hashlib.sha256("\n".join(names).encode()).hexdigest()

    table = pd.DataFrame({"parent": parents, "group": family})
    table["family"] = table.group.map({k: h(k) for k in np.unique(family)})
    if table.family.nunique() != len(np.unique(family)):
        raise ValueError("Family collision")
    return (
        table.drop(columns="group").set_index("parent", verify_integrity=True),
        x,
        sim,
    )


def partition(groups, source, target):
    source = np.asarray(source)
    omit = np.unique(groups[target])
    keep = source[~np.isin(groups[source], omit)]
    available = np.unique(groups[keep])
    if len(available) < 20:
        raise ValueError("Too few training families")
    for name, ratio in zip(LEVELS, [0.25, 0.5, 1.0], strict=True):
        select = available[: int(np.ceil(len(available) * ratio))]
        batch = keep[np.isin(groups[keep], select)]
        if set(groups[batch]) & set(omit):
            raise ValueError("Family leaked")
        yield name, batch
    yield "all_data", source


def scores():
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    panel = prep.frozen()[1]
    tau = read(TAU).set_index("parent", verify_integrity=True).sort_index()
    amy = read(AMY).set_index("parent", verify_integrity=True).sort_index()
    if len(tau) != 1516 or len(amy) != 1168 or not amy.joint.isin([False, True]).all():
        raise ValueError("Training rows changed")
    targets = tau[list(train.HEADS)].clip(-6, 6)
    materials = sorted(set(tau.index) | set(amy.index) | set(panel.parent))
    family, x, sim = groups(materials)
    fam = family.family.to_numpy()
    goal = family.index.get_indexer(panel.parent)
    if (goal < 0).any() or len(set(goal)) != len(panel):
        raise ValueError("Missing family")
    all_scores = []
    sizes = []
    base = panel[["key", "name", "inchikey", "weight"]].copy()
    base["family"] = fam[goal]
    for k, data in [("tau", targets), ("amyloid", amy[["joint"]].astype(float))]:
        which = family.index.get_indexer(data.index)
        y = data.reindex(materials).to_numpy(dtype=float)
        family[k] = family.index.isin(data.index)
        family["test"] = family.index.isin(panel.parent)
        full = sim[np.ix_(goal, which)]
        base[k + "_known"] = panel.parent.isin(data.index)
        base[k + "_nearest"] = full.max(1)
        base[k + "_family"] = np.isin(fam[goal], fam[which])
        for tag, rows in partition(fam, which, goal):
            matches = sim[np.ix_(goal, rows)]
            train_y = y[rows]
            if not np.isfinite(train_y).all():
                raise ValueError("Missing assay values")
            network = None
            if k == "tau":
                if tag == "all_data":
                    network = predict.predict(WEIGHTS, panel.parent.tolist())
                else:
                    network = train.fit_ensemble(x[rows], train_y, x[goal])
            near = train.neighbors(matches, train_y)
            estimates = {k + "_near": near}
            if network is not None:
                estimates["network"] = network
            summary = {
                "source": k,
                "training": tag,
                "train": len(rows),
                "families": len(set(fam[rows])),
                "target": len(goal),
                "target_families": len(set(fam[goal])),
                "shared_families": len(set(fam[goal]) & set(fam[rows])),
                "overlap": len(set(goal) & set(rows)),
                "max_sim": matches.max(),
                "median_sim": np.median(matches.max(axis=1)),
            }
            if tag != "all_data" and (
                summary["shared_families"]
                or summary["overlap"]
                or summary["max_sim"] >= 0.65
            ):
                raise ValueError("Related structure")
            sizes.append(summary)
            print(
                k,
                tag,
                len(rows),
                summary["families"],
                summary["shared_families"],
                round(summary["max_sim"], 3),
                flush=True,
            )
            for name, v in estimates.items():
                if not np.isfinite(v).all() or len(v) != len(goal):
                    raise ValueError("Bad output")
                part = pd.DataFrame(
                    {
                        "key": panel.key,
                        "method": name,
                        "training": tag,
                        "nearest": matches.max(1),
                    }
                )
                part["score"] = train.margin(v) if k == "tau" else v[:, 0]
                if k == "tau":
                    for h, w in zip(train.HEADS, v.T, strict=True):
                        part[h] = w
                all_scores.append(part)
    results = pd.concat(all_scores, ignore_index=True).merge(
        base, on="key", validate="m:1"
    )
    return [family.reset_index(), results, pd.DataFrame(sizes)]


def receipt():
    return {
        str(x.relative_to(ROOT)): stamp(x) for x in [*DATA, *[P / v for v in FILES]]
    }


def frozen():
    prep.frozen()
    if json.loads(CHECK.read_bytes()) != receipt():
        raise ValueError("Changed chemical models")
    return [read(P / n) for n in FILES]


def run(check):
    for name, val in zip(FILES, scores(), strict=True):
        publish(P / name, val, check)
    publish(CHECK, receipt(), check)
    frozen()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
