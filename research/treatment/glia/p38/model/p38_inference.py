"""Generate the sealed concentration panel and replay blank-adjusted neuronal RNA."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
MODELS = ROOT / "current_v17"
sys.path[:0] = [str(ROOT), str(MODELS)]
from generate import SEEDS, batches, run, snapshot
from score import decode, decoder
from v17 import configuration

FILES = {
    "formulation.source.json": "d05242cc708831f50e7d6fca2f3166ab557727e630f03ba25b063b502716a12a",
    "formulation.json": "8072a4e4eeb8075373aa79114ff8456a736c337b524c388744348d8faeb747eb",
    "current_v17/profiles.csv.gz": "62b7458352517027a6071ea21d535f0b3835bc6217880233f0d1b526e0078a54",
    "current_v17/recon_vectors.csv.gz": "b699bb4b26f7ace0f87aebd64328ef64626825deb5df583840aaa61987270be2",
    "glia/chembl.csv": "7f0d0b85be5842b0fc9a51d193f87417f840ac56cc0b92df2a144b10482bcb31",
    "glia/p38/pk.csv": "ccb32172152b418ddfa75077e61daf720a614a12f75c0bf30e38dfe5f4156a32",
    "generate.py": "bb265757ac76d13836e3a928fe10890a7dde5a7733209c6554be58bd5eafb8a5",
    "score.py": "cf724b70c6de4e11df0c4d2236a73d61dd6042e606913c4bb48be290ab6043ee",
}
DRUGS = {
    "losmapimod": ("CHEMBL1088752", "0.295"),
    "neflamapimod": ("CHEMBL119385", "0.034"),
}
FOLDS = ("fold0", "fold1", "fold2")
AXES = ("direct", "empirical", "conditional", "separate")
CAP = 8192
LOW = "0.002"


def verify():
    configuration()
    if not SEEDS == (61, 127, 293):
        raise ValueError("Seeds")
    for file, digest in FILES.items():
        if hashlib.sha256((ROOT / file).read_bytes()).hexdigest() != digest:
            raise ValueError(file)


def panel():
    data = pd.read_csv(ROOT / "glia/chembl.csv").set_index("code")
    rows = []
    for name, (code, middle) in DRUGS.items():
        r = data.loc[code]
        if (
            r.pref_name.lower() != name
            or Chem.MolToInchiKey(Chem.MolFromSmiles(r.smiles)) != r.source_key
        ):
            raise ValueError(name)
        for um, role in [
            (LOW, "low"),
            (middle, "plasma"),
            ("1", "rat"),
            ("20", "human_culture"),
        ]:
            rows.append(
                {
                    "code": code,
                    "name": name,
                    "key": r.source_key,
                    "smiles": r.smiles,
                    "um": um,
                    "role": role,
                }
            )
    return pd.DataFrame(rows)


def save(name, t, write):
    f = HERE / (name + ".csv")
    s = pd.DataFrame(t).to_csv(index=False, float_format="%.10g", lineterminator="\n")
    if write:
        f.write_text(s)
    elif f.read_text() != s:
        raise ValueError(f"{name} changed")
    print(name, len(t), flush=True)


def schedule(selected=()):
    drugs = panel().to_dict("records")

    def build(_, sd):
        for name, c, prompts, base in batches(MODELS, sd, panel=drugs, cap=CAP):
            if selected and c["profile"] not in selected:
                continue
            assert (
                c["prompt_sha256"]
                == hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
            )
            if len(prompts) != 10 or len(set(c["keys"])) != 10:
                raise ValueError("Panel or blank mismatch")
            yield name, {**c, "project": "p38"}, prompts, base

    return build


def plan(sd, write):
    rows = []
    for name, c, _, base in schedule()(None, sd):
        rows.append(
            {
                "file": name,
                "profile": c["profile"],
                "seed": c["seed"],
                "revision": c["revision"],
                "genes": len(base),
                "rows": len(c["keys"]),
                "cap": c["cap"],
                "sha256": c["prompt_sha256"],
            }
        )
    if len(rows) != 9 or {t["profile"] for t in rows} != set(FOLDS):
        raise ValueError("Schedule")
    save("prompts", rows, write)
    save("panel", panel(), write)


def contrast(records, genes):
    if not {"blank1", "blank2"} <= set(records):
        raise ValueError("Both blanks are required")
    blank = (records["blank1"] + records["blank2"]) / 2
    gap = np.linalg.norm(records["blank1"] - records["blank2"])
    frame = pd.DataFrame(
        {k: v - blank for k, v in records.items() if not k.startswith("blank")},
        index=genes,
    ).sort_index(axis=1)
    return frame, gap


@torch.inference_mode()
def replay(sd):
    torch.set_num_threads(1)
    net = decoder(sd)
    rows = []
    signal = []
    matrices = {}
    expected = set()
    for name, c, _, base in schedule()(None, sd):
        expected.add(name)
        raw = json.loads((HERE / "draws" / name).read_bytes())
        if raw["config"] != c:
            raise ValueError(name)
        meta = {"profile": c["profile"], "seed": c["seed"]}
        values = {}
        batch = []
        for key, line in zip(c["keys"], raw["rows"], strict=True):
            assert line["truncated"] == (line["tokens"] == CAP)
            values[key], n, k = decode(line, base, net)
            batch.append(
                dict(
                    **meta,
                    exposure=key,
                    tokens=line["tokens"],
                    capped=line["truncated"],
                    recognized=n,
                    unique=k,
                )
            )
        frame, gap = contrast(values, base.index)
        if frame.shape[1] != 8 or not np.isfinite(frame).all().all():
            raise ValueError("Invalid response")
        for r in batch:
            r["blank_distance"] = gap
            if r["exposure"] in frame:
                distance = np.linalg.norm(frame[r["exposure"]])
                r.update(distance=distance, above_noise=int(distance > gap))
        for drug in DRUGS:
            diff = values[drug + "@20"] - values[drug + "@" + LOW]
            signal.append(
                dict(
                    **meta,
                    name=drug,
                    distance=np.linalg.norm(diff),
                    noise=gap,
                    above=int(np.linalg.norm(diff) > gap),
                )
            )
        rows += batch
        matrices.setdefault(c["profile"], {})[c["seed"]] = frame
    if expected != {f.name for f in (HERE / "draws").glob("*.json")}:
        raise ValueError("Batch set changed")
    return matrices, rows, signal


def unit(m):
    norm = np.linalg.norm(m, axis=0)
    return m / np.where(norm > 1e-12, norm, 1.0)


def recovery(by):
    ids = []
    for p, runs in by.items():
        keys = sorted(runs[SEEDS[0]])
        groups = {"all": keys}
        for drug in DRUGS:
            groups[drug] = [k for k in keys if k.split("@")[0] == drug]
            groups[drug + "_ends"] = [drug + "@" + u for u in (LOW, "20")]
        for name, cols in groups.items():
            for s in SEEDS:
                hold = runs[s][cols].to_numpy()
                train = np.mean(
                    [runs[u][cols].to_numpy() for u in SEEDS if u != s], axis=0
                )
                d = unit(hold - hold.mean(1, keepdims=True)).T @ unit(
                    train - train.mean(1, keepdims=True)
                )
                for i, k in enumerate(cols):
                    best = np.flatnonzero(d[i] >= d[i].max() - 1e-12)
                    pick = cols[best[0]] if len(best) == 1 else "tie"
                    ids.append(
                        {
                            "profile": p,
                            "group": name,
                            "seed": s,
                            "exposure": k,
                            "matched": pick,
                            "exact": int(pick == k),
                            "options": len(cols),
                        }
                    )
    return pd.DataFrame(ids)


def means(by):
    # Define omissions at the vector level. A biological fold is not a seed.
    layers = {"all": (FOLDS, SEEDS)}
    for s in SEEDS:
        layers[f"omit_{s}"] = (FOLDS, tuple(j for j in SEEDS if j != s))
    for p in FOLDS:
        layers[f"omit_{p}"] = (tuple(q for q in FOLDS if q != p), SEEDS)
    for label, (profiles, seeds) in layers.items():
        yield label, {p: sum(by[p][s] for s in seeds) / len(seeds) for p in profiles}


def disease(by, frame):
    rows = []
    for layer, profiles in means(by):
        for p, v in profiles.items():
            g = v.index.intersection(frame.index)
            a = unit(v.loc[g].to_numpy())
            for rule in AXES:
                ref = frame.loc[g, p + "-" + rule].to_numpy()
                out = a.T @ unit(-ref)
                for k, c in zip(v, out, strict=True):
                    rows.append(
                        {
                            "layer": layer,
                            "profile": p,
                            "exposure": k,
                            "axis": rule,
                            "cosine": c,
                            "genes": len(g),
                        }
                    )
    direct = pd.DataFrame(rows)
    agg = direct.groupby(["layer", "exposure", "axis"], as_index=False).cosine.mean()
    return direct, agg


def main(args):
    verify()
    sd = snapshot()
    plan(sd, args.plan and args.write)
    if args.plan:
        return
    if args.generate:
        if not set(args.profiles) <= set(FOLDS):
            raise ValueError("Unknown fold")
        run([HERE], args.device, schedule(args.profiles))
        if args.profiles:
            return
    by, records, gaps = replay(sd)
    hits = recovery(by)
    details, scores = disease(
        by, pd.read_csv(MODELS / "recon_vectors.csv.gz", index_col="gene")
    )
    for file, data in [
        ("draw_quality", records),
        ("dose_noise", gaps),
        ("retrieval", hits),
        ("directions", details),
        ("estimates", scores),
    ]:
        save(file, data, args.write)
    print(hits.groupby(["group", "profile"]).exact.mean().unstack())
    print(pd.DataFrame(records).groupby("exposure").above_noise.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for k in ["plan", "generate", "write"]:
        p.add_argument("--" + k, action="store_true")
    p.add_argument("--device", default="cuda:1")
    p.add_argument("--profiles", nargs="*", default=[])
    args = p.parse_args()
    if (args.plan and args.generate) or (args.profiles and not args.generate):
        p.error("Use --profiles only with --generate, separate from --plan")
    main(args)
