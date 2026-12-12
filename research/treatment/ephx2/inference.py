"""Blind chemical names and apply the same challenge to nine previously frozen profiles."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from catalog import HERE, publish

ALZ = HERE.parent
sys.path[:0] = [str(ALZ), str(ALZ / "current_v17")]
from generate import SEEDS, batches, run, snapshot
from score import decode, decoder, identify
from v17 import configuration


def project_inputs(lung, bone):
    configuration()
    sources = {
        "neuron": ALZ / "current_v17",
        "basal": lung / "research/treatment/basal",
        "osteoclast": bone / "research/treatment",
    }
    checks = []
    for kind, src in sources.items():
        other = src if kind == "osteoclast" else src.parent
        configuration(other)
        assert (other / "formulation.json").read_bytes() == (
            ALZ / "formulation.json"
        ).read_bytes()
        ref = {
            "neuron": src / "mean_differences.csv.gz",
            "basal": src / "directions.csv",
            "osteoclast": bone / "results/inference_drug_panel/signatures.csv",
        }[kind]
        dirs = (
            src / "current_v17/directions.csv"
            if kind == "osteoclast"
            else src / "directions.csv"
        )
        for name, file in [
            ("profile", src / "profiles.csv.gz"),
            ("observed", ref),
            ("directions", dirs),
            ("spec", other / "formulation.source.json"),
            ("active_spec", other / "formulation.json"),
        ]:
            checks.append(
                {
                    "project": kind,
                    "item": name,
                    "source": str(file.relative_to(other.parents[1])),
                    "sha256": hashlib.sha256(file.read_bytes()).hexdigest(),
                }
            )
    return sources, pd.DataFrame(checks)


def masked(sources, cap):
    panel = pd.read_csv(HERE / "panel.csv", dtype={"um": str})
    assert len(panel) == 8 and panel.um.eq("0.1").all()
    compounds = panel.to_dict("records")

    def make(_, sd):
        for program, folder in sources.items():
            for file, config, prompts, baseline in batches(
                folder, sd, panel=compounds, cap=cap
            ):
                hidden = []
                for key, prompt in zip(config["keys"], prompts, strict=True):
                    if not key.startswith("blank"):
                        name = key.split("@")[0]
                        old = "Drug name: " + name + "\n"
                        assert prompt.count(old) == 1
                        prompt = prompt.replace(old, "Drug name: compound\n")
                    hidden.append(prompt)
                assert all(
                    not any("\nDrug name: " + n + "\n" in p for n in panel.name)
                    for p in hidden
                )
                cfg = {
                    **config,
                    "project": program,
                    "prompt_sha256": hashlib.sha256(
                        json.dumps(hidden).encode()
                    ).hexdigest(),
                }
                yield program + "-" + file, cfg, hidden, baseline

    return make


def coverage(sources):
    rows = []
    sd = snapshot()
    shift = pd.Series(
        json.loads((sd / "decoders/tahoe/mean_delta_global.json").read_text())
    )
    for kind, src in sources.items():
        frame = pd.read_csv(
            src / "profiles.csv.gz", index_col="gene", float_precision="round_trip"
        )
        for profile in frame.columns:
            x = frame[profile]
            genes = x.index.intersection(shift.index)
            mean = (x.loc[genes] + shift.loc[genes]).clip(lower=0)
            global_order = mean[mean > 0].sort_values(ascending=False, kind="stable")
            global_rank = (
                global_order.index.get_loc("EPHX2") + 1
                if "EPHX2" in global_order
                else np.nan
            )
            ordered = (
                x.loc[genes]
                .loc[lambda a: a > 0]
                .sort_values(ascending=False, kind="stable")
            )
            rank = ordered.index.get_loc("EPHX2") + 1 if "EPHX2" in ordered else np.nan
            rows.append(
                {
                    "project": kind,
                    "profile": profile,
                    "available": len(genes),
                    "in_matrix": "EPHX2" in x.index,
                    "in_decoder": "EPHX2" in shift.index,
                    "input_value": x.get("EPHX2", np.nan),
                    "positive_rank": rank,
                    "prompt": rank <= 1000,
                    "global_positive_rank": global_rank,
                    "global_prompt": global_rank <= 1000,
                }
            )
    return pd.DataFrame(rows)


def vectors(kind, folder, profile):
    f = folder / "directions.csv"
    if kind == "neuron":
        observed = pd.read_csv(folder / "mean_differences.csv.gz", index_col="gene")[
            profile
        ]
    if kind == "basal":
        observed = pd.read_csv(f, index_col="gene")[profile + "-raw"]
    if kind == "osteoclast":
        f = folder / "current_v17" / "directions.csv"
        use = "paired" if profile == "day9" else "independent"
        observed = pd.read_csv(
            folder.parents[1] / "results/inference_drug_panel/signatures.csv",
            index_col="gene",
        )[use]
    mat = pd.read_csv(f, index_col="gene")
    if kind != "osteoclast":
        mat = mat.filter(regex="^" + profile + "-")
        mat = mat.loc[mat[profile + "-empirical"] != 0]
        assert len(mat) == 256
    mean = mat.filter(regex="-empirical$")
    nets = mat.filter(regex="-(22|251)$")
    assert nets.shape[1] == 2 * mean.shape[1] > 0
    return {"direct": observed.dropna(), "empirical": mean.mean(1), "v17": nets.mean(1)}


def unit(x):
    norm = np.linalg.norm(x, axis=-1, keepdims=True)
    assert (norm > 0).all() and np.isfinite(norm).all()
    return x / norm


def match(raw, ref):
    common = raw.index.intersection(ref.index)
    return pd.Series(
        unit(raw.loc[common].values.T) @ unit(ref.loc[common].values), index=raw.columns
    ), len(common)


@torch.inference_mode()
def decoded(folder, sources, workflow):
    torch.set_num_threads(1)
    sd = snapshot()
    net = decoder(sd)
    matrices = {}
    rows = []
    keys = set()
    for file, cfg, _, baseline in workflow(folder, sd):
        kind, p, s = cfg["project"], cfg["profile"], cfg["seed"]
        path = folder / "draws" / file
        keys.add(path)
        data = json.loads(path.read_text())
        assert data["config"] == cfg
        x = {}
        if cfg["cap"] != 320:
            short = json.loads((HERE / "draws" / file).read_text())
            assert short["config"] == {**cfg, "cap": 320}
        for i, (key, line) in enumerate(zip(cfg["keys"], data["rows"], strict=True)):
            assert line["truncated"] == (line["tokens"] == cfg["cap"])
            value, n, k = decode(line, baseline, net)
            name = key.split("@")[0]
            x[name] = value
            report = {
                "project": kind,
                "profile": p,
                "seed": s,
                "name": name,
                "length": line["tokens"],
                "truncated": line["truncated"],
                "mentions": n,
                "distinct": k,
                "EPHX2": "EPHX2" in line["text"].upper().split()
                or any(w[1:].upper() == "EPHX2" for w in line["text"].split()),
            }
            if cfg["cap"] != 320:
                report["same_prefix"] = line["text"].startswith(
                    short["rows"][i]["text"]
                )
            rows.append(report)
        offset = 0.5 * (x.pop("blank1") + x.pop("blank2"))
        assert len(x) == 8
        m = {k: v - offset for k, v in x.items()}
        arm = matrices.setdefault(kind, {}).setdefault(p, {})
        assert s not in arm
        arm[s] = pd.DataFrame(m, index=baseline.index)
    assert keys == set((folder / "draws").glob("*.json")) and len(keys) == 27
    return matrices, pd.DataFrame(rows)


def predictions(matrices, sources, reference=vectors):
    all_rows = []
    matches = []
    neurons = {}
    for kind, profiles in matrices.items():
        data = {}
        for p, draws in profiles.items():
            assert set(draws) == set(SEEDS)
            data[p] = {seed: {k: x[k].values for k in x} for seed, x in draws.items()}
            refs = reference(kind, sources[kind], p)
            by_seed = [draws[s].sort_index(axis=1) for s in SEEDS]
            avg = sum(by_seed) / len(SEEDS)
            if kind == "neuron":
                neurons[p] = avg
            for s, draw in [*draws.items(), ("average", avg)]:
                frame = pd.DataFrame(index=draw.columns)
                for label, v in refs.items():
                    frame[label], frame[label + "_n"] = match(draw, -v)
                all_rows.append(
                    frame.rename_axis("name")
                    .reset_index()
                    .assign(project=kind, profile=p, seed=s)
                )
        matches.append(identify(data).assign(project=kind))
    z = pd.concat([x.add_prefix(p + "_") for p, x in neurons.items()], axis=1)
    assert z.shape[1] == 24 and z.index.is_unique and z.notna().all().all()
    return (
        pd.concat(all_rows, ignore_index=True),
        pd.concat(matches, ignore_index=True),
        z.rename_axis("gene").reset_index(),
    )


def main(args):
    sources, details = project_inputs(args.lung, args.bone)
    publish("inputs", details, args.write)
    covered = coverage(sources)
    publish("expression", covered, args.write)
    if args.check_inputs:
        print(covered.to_string(index=False))
        return
    cap = 8192 if args.long else 320
    dest = HERE / "extended" if args.long else HERE
    dest.mkdir(exist_ok=True)
    generator = masked(sources, cap)
    if args.generate:
        run([dest], args.device, generator)
    data, stats = decoded(dest, sources, generator)
    predictions_by_seed, retrieval, neurons = predictions(data, sources)
    prefix = "extended/" if args.long else ""
    for name, table in [
        ("draw_stats", stats),
        ("projections", predictions_by_seed),
        ("retrieval", retrieval),
    ]:
        publish(prefix + name, table, args.write)
    # Keep the signed responses needed for the independent genetic comparison.
    content = neurons.to_csv(index=False, float_format="%.8g").encode()
    import gzip

    f = dest / "neurons.csv.gz"
    if args.write:
        f.write_bytes(gzip.compress(content, mtime=0))
    else:
        assert gzip.decompress(f.read_bytes()) == content
    print(stats.groupby("project").truncated.agg(["size", "sum"]))
    print(retrieval.groupby("project").correct.agg(["size", "sum"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lung", type=Path)
    parser.add_argument("bone", type=Path)
    parser.add_argument("--device", default="cuda:0")
    for arg in ("long", "generate", "write", "check-inputs"):
        parser.add_argument("--" + arg, action="store_true")
    main(parser.parse_args())
