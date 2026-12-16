"""Check the failed operation with higher precision without changing any predictions."""

import argparse
import json
import os
import traceback
from pathlib import Path

import numpy as np
import torch
from scipy.special import softmax

from decide import design, propose


def test(fraction=100, seed=22):
    x, y, w, _ = design(fraction)
    theta = np.random.default_rng(seed).uniform(-1, 1, (64, 16))
    scores = np.average(
        (x @ softmax(4 * theta, axis=1).T - y[:, None]) ** 2, axis=0, weights=w
    )
    examples = theta[np.argsort(scores, kind="stable")[:24]]
    try:
        for _ in propose(examples, seed):
            pass
    except RuntimeError as error:
        cause = error.__cause__
        if not isinstance(cause, torch.linalg.LinAlgError):
            raise
        out = {
            "seed": seed,
            "fraction": fraction,
            "environment": os.environ.get("MKL_CBWR"),
            "failure": str(error),
            "torch": str(torch.__version__),
            "cause": str(cause),
        }
        for frame, _ in traceback.walk_tb(cause.__traceback__):
            if "whitened" not in frame.f_locals or "gram" not in frame.f_locals:
                continue
            a = frame.f_locals["whitened"].detach().cpu()
            b = frame.f_locals["gram"].detach().cpu()
            out["operation"] = frame.f_code.co_name
            out["shape"] = list(a.shape)
            out["finite"] = bool(torch.isfinite(a).all() and torch.isfinite(b).all())
            observed = b + 1e-3 * torch.eye(b.shape[-1])
            indices = torch.where(torch.linalg.cholesky_ex(observed).info != 0)[0]
            exact = a.double() @ a.double().transpose(-1, -2) + 1e-3 * torch.eye(
                b.shape[-1], dtype=torch.float64
            )
            out["float32_failures"] = indices.tolist()
            out["float64_failures"] = torch.where(
                torch.linalg.cholesky_ex(exact).info != 0
            )[0].tolist()
            if len(indices):
                out["min_eigenvalue_saved"] = float(
                    torch.linalg.eigvalsh(observed[indices].double()).min()
                )
                out["min_eigenvalue_recomputed"] = float(
                    torch.linalg.eigvalsh(exact[indices]).min()
                )
        return out
    raise ValueError("Failure did not recur")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    r = cli.parse_args()
    path = Path("diagnostic.json")
    data = json.dumps(test(), indent=2) + "\n"
    if r.check:
        if path.read_text() != data:
            raise ValueError("Numerical diagnostic changed")
    else:
        path.write_text(data)
    print(data)
