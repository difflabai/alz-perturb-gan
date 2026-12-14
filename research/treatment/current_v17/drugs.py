"""Compare matched CellGemma residuals on observed and generated donor contrasts."""

import argparse
import json
import sys

import pandas as pd
import torch

from diagnose import report, weights
from v17 import HERE, configuration

sys.path.insert(0, str(HERE.parent))
from generate import batches, snapshot
from score import compare, decode, decoder, identify, unit

ORIGIN = HERE
EXTENDED = HERE / "extended"
FAVORABLE = {"memantine@5", "GNE-3511@0.78", "saracatinib@0.01"}
ADVERSE = {"atorvastatin@0.0202", "8-hydroxyefavirenz@0.01", "digoxin@5", "ouabain@5"}


def references_for(profile, directions):
    raw = pd.read_csv(HERE / "mean_differences.csv.gz", index_col="gene")
    return {"observed": raw[profile], **weights(directions, fold=profile)}


def decision(frame, matches):
    assert len(frame) == 153 and len(matches) == 135
    refs = ["observed", "empirical", "v17"]
    paired, table = compare(frame, refs)
    assert table.batches.eq(9).all()
    stats = []
    repeat = matches.groupby("exposure", as_index=False)[
        ["correct", "same_molecule"]
    ].sum()
    table = table.merge(repeat, on="exposure", validate="one_to_one")
    for method in refs:
        key = "delta_" + method
        table["rank_" + method] = (
            table[key].rank(method="min", ascending=False).astype(int)
        )
        favorable, adverse = [
            table.set_index("exposure").loc[sorted(s), key]
            for s in (FAVORABLE, ADVERSE)
        ]
        stats.append(
            {
                "method": method,
                "worst_favorable": favorable.idxmin(),
                "best_adverse": adverse.idxmax(),
                "ordered_pairs": int(
                    (favorable.to_numpy()[:, None] > adverse.to_numpy()).sum()
                ),
                "out_of": len(favorable) * len(adverse),
                "passes": favorable.min() > adverse.max(),
            }
        )
        # Also record whether the predicted change clears each blank individually.
        tmp = paired.assign(clear=paired[key] > paired["blank_gap_" + method] / 2)
        table["above_both_" + method] = table.exposure.map(
            tmp.groupby("exposure").clear.sum()
        )
    guards = pd.DataFrame(stats)
    table["all_draws_clear_both"] = (
        table[["above_both_" + m for m in refs]].eq(9).all(axis=1)
    )
    table["eligible"] = (
        guards.passes.all() & table.all_draws_clear_both & table.correct.ge(6)
    )
    return {"drug_pairs": paired, "decision": table, "guardrails": guards}


@torch.inference_mode()
def compute(cap, return_matrices=False, references=references_for):
    configuration()
    torch.set_num_threads(1)
    sd = snapshot()
    net = decoder(sd)
    directions = pd.read_csv(HERE / "directions.csv")
    folder = ORIGIN if cap == 320 else EXTENDED
    rows = []
    matrices = {}
    files = set()
    loaded = {}
    for filename, cfg, _, baseline in batches(ORIGIN, sd, cap=cap):
        path = folder / "draws" / filename
        assert path not in files
        files.add(path)
        batch = json.loads(path.read_text())
        assert batch["config"] == cfg and len(set(cfg["keys"])) == len(cfg["keys"])
        profile, seed = cfg["profile"], cfg["seed"]
        vecs = matrices.setdefault(profile, {}).setdefault(seed, {})
        if profile not in loaded:
            basis = references(profile, directions)
            loaded[profile] = (
                baseline.index,
                {
                    name: -unit(ref.reindex(baseline.index).fillna(0).to_numpy())
                    for name, ref in basis.items()
                },
            )
        genes, refs = loaded[profile]
        assert genes.equals(baseline.index)
        for key, draw in zip(cfg["keys"], batch["rows"], strict=True):
            assert 0 <= draw["tokens"] <= cap and draw["truncated"] == (
                draw["tokens"] == cap
            )
            x, n, k = decode(draw, baseline, net)
            if not k:
                raise ValueError(f"Undecodable {path.name} {key}")
            if key not in {"blank1", "blank2"}:
                vecs[key] = x
            rows.append(
                {
                    "profile": profile,
                    "seed": seed,
                    "exposure": key,
                    "tokens": draw["tokens"],
                    "capped": draw["truncated"],
                    "unique": k,
                    "recognized": n,
                    **{name: x @ w for name, w in refs.items()},
                }
            )
    assert files == set((folder / "draws").glob("*.json"))
    if return_matrices:
        return matrices
    frame = pd.DataFrame(rows)
    matches = identify(matrices)
    matches["same_molecule"] = (
        matches.exposure.str.rsplit("@", n=1)
        .str[0]
        .eq(matches.closest.str.rsplit("@", n=1).str[0])
    )
    return {"drug_scores": frame, "retrieval": matches, **decision(frame, matches)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--long", action="store_true")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    tables = compute(8192 if args.long else 320)
    for key in ("decision", "guardrails"):
        if key in tables:
            print(tables[key].to_string(index=False))
    prefix = "long_" if args.long else ""
    report({prefix + k: v for k, v in tables.items()}, args.write)
