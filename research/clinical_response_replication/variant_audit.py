"""Check which registered primary/challenger fits actually changed trained tensors."""

import json
from pathlib import Path

import pandas as pd
import torch

ROOT = Path(__file__).resolve().parent
RESEARCH = ROOT.parent


def tensors(obj, path=()):
    if isinstance(obj, torch.Tensor):
        yield path, obj
    elif isinstance(obj, dict):
        for name, child in obj.items():
            yield from tensors(child, (*path, name))
    elif isinstance(obj, (list, tuple)):
        for index, child in enumerate(obj):
            yield from tensors(child, (*path, index))


def load(path):
    return dict(tensors(torch.load(path, map_location="cpu", weights_only=True)))


def compare(left, right):
    if not left.keys() == right.keys() or not left:
        raise ValueError("Checkpoint tensor sets differ")
    changed = 0
    for key, x in left.items():
        y = right[key]
        if x.shape != y.shape or x.dtype != y.dtype:
            raise ValueError(f"Tensor metadata differs at {key}")
        changed += int(not torch.equal(x, y))
    return changed


def main():
    torch.set_num_threads(1)
    rows = []
    config = json.loads((RESEARCH / "patient_outcomes/formulation.json").read_text())
    s1, s2 = config["seeds"]
    for rel in (ROOT / "variant_groups.txt").read_text().splitlines():
        group = RESEARCH / rel
        first = load(group / f"primary-{s1}.pt")
        second = load(group / f"primary-{s2}.pt")
        seed_delta = compare(first, second)
        for seed, base in ((s1, first), (s2, second)):
            rows.append(
                {
                    "fit_group": rel,
                    "seed": seed,
                    "tensors": len(base),
                    "different_tensors_vs_challenger": compare(
                        base, load(group / f"challenger-{seed}.pt")
                    ),
                    "different_primary_tensors_between_seeds": seed_delta,
                }
            )
    pd.DataFrame(rows).to_csv(ROOT / "variant_audit.csv", index=False)


if __name__ == "__main__":
    main()
