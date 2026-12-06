"""Check frozen forecast scores by integrating the same rules over beta densities."""

import json

import numpy as np
import pandas as pd
from scipy.linalg import eigh_tridiagonal
from scipy.special import expit, logit
from scipy.stats import binom

from forecast import ROOT, predict_queries


def beta_rule(events, total, order):
    # Jacobi recurrence for the normalized Beta(e+1/2,n-e+1/2) measure.
    # The first eigenvector components give weights without enormous beta constants.
    alpha, beta = total - events - 0.5, events - 0.5
    s = alpha + beta
    k = np.arange(order, dtype=float)
    diagonal = (beta**2 - alpha**2) / ((2 * k + s) * (2 * k + s + 2))
    k = k[1:]
    off = (
        2
        / (2 * k + s)
        * np.sqrt(
            k * (k + alpha) * (k + beta) * (k + s) / ((2 * k + s - 1) * (2 * k + s + 1))
        )
    )
    nodes, vectors = eigh_tridiagonal(diagonal, off, lapack_driver="stev")
    points, weights = (nodes + 1) / 2, vectors[0] ** 2
    np.testing.assert_allclose(
        [weights.sum(), weights @ points],
        [1, (events + 0.5) / (total + 1)],
        atol=1e-13,
        rtol=0,
    )
    return points, weights


def integrate(plan, observed, order):
    (av, aw), (cv, cw), (lv, lw) = [
        beta_rule(*plan[k], order)
        for k in ("source_treated", "source_control", "target_control")
    ]
    a, c = np.meshgrid(av, cv, indexing="ij")
    w = np.outer(aw, cw)
    # Discard only negligible mass before allocating the arrays of model queries.
    keep = w > 1e-26
    if w[~keep].sum() > 1e-21:
        raise ValueError("Quadrature truncation exceeds tolerance")
    a, c, w = a[keep], c[keep], w[keep]
    w /= w.sum()
    unit = np.sqrt(
        sum(
            1 / e + 1 / (n - e)
            for e, n in [plan["source_treated"], plan["source_control"]]
        )
    )
    d = plan["direction"]
    x = d * (logit(a) - logit(c)) / unit
    q = pd.DataFrame(dict(key=np.arange(len(x)), x=x, unit=unit, panel="quadrature"))
    out = predict_queries(q)
    learned = out.loc[out.panel.eq("quadrature")].groupby("method", sort=False)
    rows = []
    for panel, local, weights in [
        ("local control", lv[None, :], w[:, None] * lw),
        ("source only", c[:, None], w[:, None]),
    ]:
        risks = {
            "source_risk": a[:, None],
            "risk_difference": np.clip(local + (a - c)[:, None], 0, 1),
            "risk_ratio": np.minimum(local * (a / c)[:, None], 1),
        }
        for name, g in learned:
            f = g.sort_values("key").audit_prediction.to_numpy() * unit * d
            risks[name] = expit(logit(local) + f[:, None])
        for method, risk in risks.items():
            mean = np.sum(weights * risk)
            mass = np.sum(weights * binom.pmf(observed, plan["target_treated_n"], risk))
            rows.append(
                dict(
                    order=order,
                    panel=panel,
                    method=method,
                    mean_risk=mean,
                    negative_log_score=-np.log(mass),
                )
            )
    return rows


def main():
    plan = json.loads((ROOT / "design.json").read_text())
    events = json.loads((ROOT / "observed.json").read_text())["treated_events"]
    rows = []
    for order in (16, 32, 64):
        rows.extend(integrate(plan, events, order))
    pd.DataFrame(rows).to_csv(
        ROOT / "quadrature.csv", index=False, float_format="%.12g"
    )


if __name__ == "__main__":
    main()
