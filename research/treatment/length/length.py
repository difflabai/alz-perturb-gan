"""Compare the same seeded CellGemma responses under 320- and 8,192-token caps."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from generate import batches, run, snapshot
from score import compare, decode, decoder, identify, references, unit

CAP = 8192
ORIGIN = (
    HERE.parent / "exposure"
    if (HERE.parent / "exposure" / "panel.json").exists()
    else HERE.parent
)


def long_batches(folder, model_dir):
    assert folder == HERE
    yield from batches(ORIGIN, model_dir, cap=CAP)


@torch.inference_mode()
def compute():
    torch.set_num_threads(1)
    sd = snapshot()
    net = decoder(sd)
    refs, _ = references()
    records = []
    samples = {}
    expected = set()
    for file, cfg, _, base in long_batches(HERE, sd):
        expected.add(file)
        long = json.loads((HERE / "draws" / file).read_text())
        short = json.loads((ORIGIN / "draws" / file).read_text())
        assert cfg == long["config"]
        assert {**cfg, "cap": 320} == short["config"]
        weights = {
            k: -unit(v.reindex(base.index).fillna(0).to_numpy())
            for k, v in refs.items()
        }
        profile, seed = cfg["profile"], cfg["seed"]
        bag = samples.setdefault(profile, {}).setdefault(seed, {})
        for key, r, original in zip(
            cfg["keys"], long["rows"], short["rows"], strict=True
        ):
            assert r["tokens"] <= CAP and r["truncated"] == (r["tokens"] == CAP)
            assert r["tokens"] >= original["tokens"]
            prefix = r["text"].startswith(original["text"])
            if not original["truncated"]:
                assert original == r
            residual, n, k = decode(r, base, net)
            assert k > 0 and n >= k
            tokens = r["text"].split()
            if r["truncated"] and not r["text"][-1].isspace():
                tokens.pop()
            plus = sum(
                w.startswith("+") and w[1:].upper() in base.index for w in tokens
            )
            if key not in ("blank1", "blank2"):
                bag[key] = residual
            records.append(
                {
                    "profile": profile,
                    "seed": seed,
                    "exposure": key,
                    "tokens": r["tokens"],
                    "capped": r["truncated"],
                    "prefix_matches": prefix,
                    "recognized": n,
                    "up": plus,
                    "down": n - plus,
                    "distinct": k,
                    **{k: residual @ v for k, v in weights.items()},
                }
            )
    assert expected == {q.name for q in (HERE / "draws").glob("*.json")}
    frame = pd.DataFrame(records)
    paired, summary = compare(frame, refs)
    matches = identify(samples)
    initial = pd.read_csv(ORIGIN / "paired.csv")
    joined = initial.merge(
        paired,
        on=["profile", "seed", "exposure"],
        validate="one_to_one",
        suffixes=("_short", "_long"),
    )
    assert len(joined) == len(paired) == len(initial)
    rows = []
    for k in refs:
        a = joined[f"delta_{k}_short"]
        b = joined[f"delta_{k}_long"]
        within = [
            g[f"delta_{k}_short"].corr(g[f"delta_{k}_long"], method="spearman")
            for _, g in joined.groupby(["profile", "seed"])
        ]
        rows.append(
            {
                "reference": k,
                "draws": len(a),
                "same_sign": int((np.sign(a) == np.sign(b)).sum()),
                "pooled_spearman": a.corr(b, method="spearman"),
                "median_within_batch_spearman": np.median(within),
            }
        )
    return {
        "scores": frame,
        "paired": paired,
        "summary": summary,
        "matches": matches,
        "stability": pd.DataFrame(rows),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--generate", action="store_true")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if args.generate:
        run([HERE], args.device, long_batches)
    for name, data in compute().items():
        path = HERE / (name + ".csv")
        if args.write:
            data.to_csv(path, index=False, float_format="%.10g")
        else:
            pd.testing.assert_frame_equal(
                data, pd.read_csv(path), check_dtype=False, rtol=1e-6, atol=1e-8
            )
        print(name, len(data), "rows")
