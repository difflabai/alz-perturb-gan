"""Decode cached CellGemma responses, test repeatability and compare with matched blanks."""

import argparse
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from generate import HERE, MODEL, REVISION, SEEDS, batches
from huggingface_hub import snapshot_download
from safetensors.torch import load_file
from targets import references
from torch import nn


def decoder(model_dir):
    # Architecture and mean-global feature encoding from Google's model card.
    folder = model_dir / "decoders/tahoe"
    cfg = json.loads((folder / "config.json").read_text())
    dim = cfg["input_dim"] + 1
    bn = nn.BatchNorm1d(dim)
    layers = [bn]
    for width in cfg["hidden_dims"]:
        layers.extend((nn.Linear(dim, width), nn.ReLU()))
        dim = width
    model = nn.Module()
    model.bn0 = bn
    model.mlp = nn.Sequential(*layers, nn.Linear(dim, 1))
    model.load_state_dict(load_file(folder / "model.safetensors"))
    return model.mlp.eval()


def decode(row, baseline, net):
    # A capped sequence can end inside a gene symbol.
    words = row["text"].split()
    if row["truncated"] and words and not row["text"][-1].isspace():
        words.pop()
    up, down = (
        [
            w[1:].upper()
            for w in words
            if w.startswith(sign) and w[1:].upper() in baseline.index
        ]
        for sign in ("+", "-")
    )
    indices = baseline.index.get_indexer(up + down)
    out = np.zeros(len(baseline))
    if len(indices):
        features = [
            [direction, rank, len(up), len(down), *([0] * 7), 1]
            for direction, genes in [(1, up), (0, down)]
            for rank, _ in enumerate(genes)
        ]
        ctrl = torch.tensor(baseline.values[indices], dtype=torch.float32)
        x = net(
            torch.cat(
                [torch.tensor(features, dtype=torch.float32), ctrl[:, None]], dim=1
            )
        ).flatten()
        safe = ctrl - torch.where(x >= 0, 1e-6, -1e-6)
        delta = (
            torch.where(x > 0, x, safe * (torch.exp((x / safe).clamp(max=88)) - 1))
            + 1e-6
        )
        # Match the decoder's assignment order for repeated genes.
        out[indices] = delta.numpy()
    assert np.isfinite(out).all()
    return out, len(indices), len(np.unique(indices))


def unit(x):
    length = np.linalg.norm(x)
    if not np.isfinite(length) or length == 0:
        raise ValueError("Empty reference or uninformative replicate")
    return x / length


def identify(matrices):
    """Can we match each exposure to its other seeds, ignoring a shared profile effect?"""
    ids = []
    for profile, by_seed in matrices.items():
        for seed, draws in by_seed.items():

            def centered(rows, keys):
                m = np.stack([rows[key] for key in keys])
                return m - m.mean(axis=0)

            keys = sorted(draws)
            test = centered(draws, keys)
            train = np.mean(
                [centered(by_seed[s], keys) for s in SEEDS if s != seed], axis=0
            )
            sim = np.stack(list(map(unit, test))) @ np.stack(list(map(unit, train))).T
            for i, key in enumerate(keys):
                winners = np.flatnonzero(sim[i] == sim[i].max())
                ids.append(
                    {
                        "profile": profile,
                        "seed": seed,
                        "exposure": key,
                        "closest": keys[winners[0]] if len(winners) == 1 else "tie",
                        "correct": len(winners) == 1 and i == winners[0],
                        "same_similarity": sim[i, i],
                        "best_other": np.delete(sim[i], i).max(),
                    }
                )
    return pd.DataFrame(ids)


def compare(data, refs):
    rows = []
    for (profile, seed), batch in data.groupby(["profile", "seed"]):
        group = batch.set_index("exposure")
        blanks = group.loc[["blank1", "blank2"], list(refs)]
        for name in group.index.drop(blanks.index):
            effect = group.loc[name, list(refs)].astype(float) - blanks.mean()
            gap = blanks.max() - blanks.min()
            rows.append(
                dict(
                    profile=profile,
                    seed=seed,
                    exposure=name,
                    **{f"delta_{k}": effect[k] for k in refs},
                    **{f"blank_gap_{k}": gap[k] for k in refs},
                    positive_all=(effect > 0).all(),
                    above_gap_all=(effect > gap).all(),
                )
            )
    paired = pd.DataFrame(rows)
    by_drug = paired.groupby("exposure")
    summary = by_drug[[f"delta_{k}" for k in refs]].median()
    summary["positive_all"] = by_drug.positive_all.sum()
    summary["above_gap_all"] = by_drug.above_gap_all.sum()
    summary["batches"] = by_drug.size()
    return paired, summary.reset_index()


@torch.inference_mode()
def score(folder):
    torch.set_num_threads(1)
    model_dir = Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=[
                "decoders/tahoe/*.json",
                "decoders/tahoe/model.safetensors",
            ],
        )
    )
    net = decoder(model_dir)
    refs, extra = references()
    rows = []
    matrices = {}
    weights = {}
    expected = set()
    for filename, cfg, _, baseline in batches(folder, model_dir):
        assert len(set(cfg["keys"])) == len(cfg["keys"])
        expected.add(filename)
        batch = json.loads((folder / "draws" / filename).read_text())
        assert batch["config"] == cfg
        profile, seed = cfg["profile"], cfg["seed"]
        if not weights:
            for name, ref in refs.items():
                v = ref.reindex(baseline.index).fillna(0).to_numpy()
                weights[name] = -unit(v)
                print(name, np.count_nonzero(v), "nonzero genes")
        vectors = matrices.setdefault(profile, {}).setdefault(seed, {})
        for key, r in zip(cfg["keys"], batch["rows"], strict=True):
            assert 0 <= r["tokens"] <= cfg["cap"] and r["truncated"] == (
                r["tokens"] == cfg["cap"]
            )
            residual, total, unique = decode(r, baseline, net)
            if unique == 0:
                raise ValueError(f"Missing residual in {filename}: {key}")
            if key not in ("blank1", "blank2"):
                vectors[key] = residual
            rows.append(
                dict(
                    profile=profile,
                    seed=seed,
                    exposure=key,
                    tokens=r["tokens"],
                    capped=r["truncated"],
                    recognized=total,
                    unique=unique,
                    **{k: residual @ v for k, v in weights.items()},
                )
            )
    assert expected == {p.name for p in (folder / "draws").glob("*.json")}
    data = pd.DataFrame(rows)
    paired, summary = compare(data, refs)
    matches = identify(matrices)
    print(
        len(data),
        "draws,",
        data.capped.sum(),
        "capped. Median distinct genes",
        data.unique.median(),
    )
    print("Matched exposure", matches.correct.sum(), "of", len(matches))
    print(summary.to_string(index=False))
    if folder.resolve() != HERE:
        extra = {}
    return {
        "scores.csv": data,
        "paired.csv": paired,
        "summary.csv": summary,
        "matches.csv": matches,
        **{k: v.reset_index() for k, v in extra.items()},
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare against committed tables without writing",
    )
    parser.add_argument(
        "--panel", default=".", help="Panel directory relative to this script"
    )
    args = parser.parse_args()
    folder = HERE / args.panel
    for filename, frame in score(folder).items():
        path = folder / filename
        csv = frame.to_csv(index=False, float_format="%.9g")
        if args.check:
            pd.testing.assert_frame_equal(
                pd.read_csv(io.StringIO(csv)), pd.read_csv(path), rtol=1e-5, atol=1e-7
            )
        else:
            path.write_text(csv)
