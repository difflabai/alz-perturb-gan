"""Check the saved full-training generators and repeat the held-out predictions."""

import argparse
import shutil
from pathlib import Path

import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import completion_fit as fit
    import completion_transfer as transfer
    from linked_fit import STEPS, stamp
require_local(fit, transfer)
ARCHIVE = fit.OUT / "models"


def check(cache=None):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    f, m, _ = fit.locked()
    step = max(STEPS)
    order = fit.tasks()
    archive_paths = set()
    checked = 0
    for i, (scope, arm, seed) in enumerate(order):
        if not scope.startswith("full-"):
            continue

        def subset(df, scope=scope, arm=arm, seed=seed):
            return df[
                (df.scope == scope)
                & (df.method == arm)
                & (df.seed == seed)
                & (df.step == step)
            ]

        (info,) = subset(m).itertuples()
        name = Path(f"net-{i}") / f"{step}.npz"
        path = ARCHIVE / name
        if cache is not None:
            source = cache / name
            if stamp(source) != info.params_sha256:
                raise ValueError("Wrong weights")
            path.parent.mkdir(exist_ok=True, parents=True)
            shutil.copyfile(source, path)
        archive_paths.add(path)
        draws = transfer.load_draw(path, seed, info)
        _, q, _, _, sd, _ = fit.training(scope)
        estimates = fit.paired.predict(q, draws, sd)
        expected = subset(f)
        pd.testing.assert_frame_equal(
            estimates.reset_index(drop=True),
            expected[estimates.columns].reset_index(drop=True),
            check_exact=True,
            check_dtype=False,
        )
        checked += len(estimates)
    if (
        len(archive_paths) != 24
        or set(ARCHIVE.rglob("*.npz")) != archive_paths
        or checked != len(fit.panel()) * 6
    ):
        raise ValueError("Unexpected predictions or files")
    print(
        f"{len(archive_paths)} generators, {checked} held-out estimates reproduced exactly",
        flush=True,
    )
    transfer.run(ARCHIVE, True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--check", action="store_true")
    group.add_argument("--copy-from", type=Path)
    args = parser.parse_args()
    check(args.copy_from)
