"""Regenerate the original donor splits for ParticleGAN version comparison."""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

from v17 import HERE, SEEDS, Space, configuration

ROOT = HERE.parent


def inputs(group, source):
    if group == "current_v17":
        from inputs import spaces

        if (HERE / "refit.py").exists():
            yield from spaces(source, check_control=False)
        else:
            yield from spaces(source)
    elif group == "basal":
        sys.path.insert(0, str(ROOT / group))
        from cohort import spaces

        yield from spaces(source)
    elif group == "cilia":
        sys.path.insert(0, str(ROOT / group))
        import paired_model as m

        x = m.paired(source)
        seen = {}
        for fold in range(len(m.HOLD)):
            for count in m.SIZES:
                s = m.build(x, fold, count).space
                if s.name in seen:
                    assert s.signature() == seen[s.name]
                    continue
                seen[s.name] = s.signature()
                yield s
    elif group == "human_targets/cells":
        sys.path.insert(0, str(ROOT / group))
        import paired

        xx, y, _, _, fold, receipt = paired.validated(source)
        for cell in paired.CELLS:
            for k in range(3):
                s, _, root = paired.space_and_root(xx[cell], y, fold, receipt, cell, k)
                assert root == ROOT / group
                yield s
    elif group == "vascular":
        sys.path.insert(0, str(ROOT / group))
        import vascular_model as m

        meta, x = m.inputs(source)
        for i in range(3):
            yield m.space(x["microglia"], meta, i)
    else:
        raise ValueError(group)


def prepare(group, source, out):
    torch.set_num_threads(1)
    configuration()
    torch.use_deterministic_algorithms(True)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    seen = set()
    for s in inputs(group, source):
        s.validate()
        for seed in SEEDS:
            name = f"{s.name}-{seed}.npz"
            seen.add(name)
            for sub in ("fit", "independent"):
                with np.load(ROOT / group / sub / name, allow_pickle=False) as state:
                    if (
                        state["training_sha256"].item() != s.signature()
                        or state["seed"].item() != seed
                    ):
                        raise ValueError(f"Input mismatch for {name}")
        # Work only with a private local cache. Never include donor coordinates in the audit report.
        path = out / (s.name + ".npz")
        np.savez_compressed(path, **vars(s))
        path.chmod(0o600)
        with np.load(path, allow_pickle=False) as saved:
            if restore(saved).signature() != s.signature():
                raise ValueError("Cache mismatch")
        print(group, s.name, len(s.train), s.signature()[:10], flush=True)
    for sub in ("fit", "independent"):
        if {p.name for p in (ROOT / group / sub).glob("*.npz")} != seen:
            raise ValueError("Not all folds registered")


def restore(data):
    return Space(**{k: (v.item() if k == "name" else v) for k, v in data.items()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("group")
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    a = parser.parse_args()
    os.umask(0o077)
    if a.output.resolve().is_relative_to(ROOT.parents[1]):
        parser.error("Choose a private cache outside this checkout")
    prepare(a.group, a.source, a.output / a.group / "splits")
