"""Post hoc check using the first 250 recognized signed genes of all outputs."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from comparison import drug_order, score_archive
from p38_inference import (
    HERE,
    MODELS,
    contrast,
    decode,
    decoder,
    disease,
    plan,
    recovery,
    save,
    schedule,
    snapshot,
    verify,
)


def crop(row, genes, keep=250):
    words = row["text"].split()
    if row["truncated"] and words and not row["text"][-1].isspace():
        words.pop()
    recognized = [
        w for w in words if w.startswith(("+", "-")) and w[1:].upper() in genes
    ]
    if len(recognized) < keep:
        raise ValueError("Cannot compare at a common length")
    return {"text": " ".join(recognized[:keep]), "truncated": False}


@torch.inference_mode()
def common(sd):
    net = decoder(sd)
    by = {}
    checks = []
    for file, settings, _, base in schedule()(None, sd):
        d = json.loads((HERE / "draws" / file).read_text())
        if d["config"] != settings:
            raise ValueError("Unmatched inputs")
        records = {}
        for key, row in zip(settings["keys"], d["rows"], strict=True):
            v, n, _ = decode(crop(row, base.index), base, net)
            if n != 250:
                raise ValueError("Inconsistent length")
            records[key] = v
        batch, noise = contrast(records, base.index)
        for key in batch:
            checks.append(
                {
                    "profile": settings["profile"],
                    "seed": settings["seed"],
                    "exposure": key,
                    "noise": noise,
                    "distance": np.linalg.norm(batch[key]),
                }
            )
        by.setdefault(settings["profile"], {})[settings["seed"]] = batch
    return by, pd.DataFrame(checks)


def run(folder, write):
    verify()
    sd = snapshot()
    plan(sd, False)
    torch.set_num_threads(1)
    frame = pd.read_csv(MODELS / "recon_vectors.csv.gz", index_col="gene")
    by, details = common(sd)
    rec = recovery(by)
    _, est = disease(by, frame)
    _, pk = score_archive(folder, by, frame)
    if len(details) != 72 or len(rec) != 180 or len(pk) != 560:
        raise ValueError("Missing comparison")
    for name, d in [
        ("recovery", rec),
        ("noise", details),
        ("rat", drug_order(est)),
        ("scores", est),
        ("protein", pk),
    ]:
        save("short_" + name, d, write)
    print(rec.groupby("group").exact.sum())
    print(details.distance.gt(details.noise).groupby(details.exposure).sum())
    print(pk.high_pass.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("protein", type=Path)
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    run(a.protein, a.write)
