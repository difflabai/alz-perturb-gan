"""Technical control for learning a known negative association with the shipped trainer."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_fit as a
require_local(a)


def smoke(wheel, check):
    a.release.audit(wheel)
    points = np.linspace(-3, 3, 35)
    rows = pd.DataFrame(
        {
            "key": np.arange(35),
            "trial": np.arange(35),
            "x": points,
            "y": -3 * points + 2,
        }
    )
    q = pd.DataFrame(
        {"trial": np.arange(5), "x": np.array([-1.9, -1.1, 0.1, 1.1, 1.9])}
    )
    out = []
    for arm in a.METHODS:
        pred, diag = a.fit(rows, q, arm, 22, (100,))
        rho = diag.draw_rho.iloc[0]
        order = np.all(np.diff(pred.pred) < 0)
        if (arm == "broken" and abs(rho) >= 0.5) or (
            arm != "broken" and (not order or rho >= -0.95)
        ):
            raise ValueError("Synthetic test cannot recover the known direction")
        out.append(
            {
                "method": arm,
                "draw_correlation": rho,
                "ordered": order,
                "mae": np.abs(pred.pred - (2 - 3 * q.x)).mean(),
            }
        )
    a.publish(a.OUT / "synthetic.csv", pd.DataFrame(out), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("wheel", type=Path)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    smoke(args.wheel, args.check)
