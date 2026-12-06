"""Score frozen forecasts and test for benefit in at least two distinct trials."""

import numpy as np
import pandas as pd
from forecast import PREVIOUS, ROOT, Z, thresholds
from scipy.stats import fisher_exact, norm
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import test_proportions_2indep


def save(name, frame):
    frame.to_csv(ROOT / (name + ".csv"), index=False, float_format="%.15g")


def trials():
    groups = [
        pd.read_csv(PREVIOUS / "anchors.csv").assign(panel="anchor"),
        pd.read_csv(PREVIOUS / "confirmations.csv").assign(panel="original"),
    ]
    extra = ROOT / "additional.csv"
    if extra.exists():
        groups.append(pd.read_csv(extra).assign(panel="additional"))
    data = pd.concat(groups, ignore_index=True)
    if data.trial.duplicated().any() or not (data.se > 0).all():
        raise ValueError("Expected distinct trials with positive uncertainty")
    return data


def study_evidence(data):
    rows = []
    for s in data.itertuples():
        if hasattr(s, "rate_ratio"):
            lower = -np.log(s.upper95)
        elif hasattr(s, "active_minus_placebo"):
            lower = -s.upper95 * 78 / s.weeks
        else:
            lower = s.effect - Z * s.se
        for margin, target in thresholds().items():
            if hasattr(s, "treated_events"):
                if margin == 0:
                    p = fisher_exact(
                        [
                            [s.treated_events, s.treated_n - s.treated_events],
                            [s.placebo_events, s.placebo_n - s.placebo_events],
                        ],
                        alternative="less",
                    ).pvalue
                else:
                    p = test_proportions_2indep(
                        s.treated_events,
                        s.treated_n,
                        s.placebo_events,
                        s.placebo_n,
                        value=1 - margin,
                        method="score",
                        compare="ratio",
                        alternative="smaller",
                    ).pvalue
            else:
                p = norm.sf((s.effect - target) / ((s.effect - lower) / Z))
            rows.append(
                {
                    "panel": s.panel,
                    "drug": s.drug,
                    "trial": s.trial,
                    "margin": margin,
                    "effect": s.effect,
                    "se": s.se,
                    "normal_lower": s.effect - Z * s.se,
                    "lower_benefit_limit": lower,
                    "normal_success": s.effect - Z * s.se > target,
                    "lower_limit_success": lower > target,
                    "one_sided_p": p,
                }
            )
    return pd.DataFrame(rows)


def replication(evidence):
    rows = []
    for pool in (
        ["original", "extended"]
        if (evidence.panel == "additional").any()
        else ["original"]
    ):
        panel = (
            evidence if pool == "extended" else evidence[evidence.panel != "additional"]
        )
        for (drug, margin), g in panel.groupby(["drug", "margin"]):
            p = np.sort(g.one_sided_p)
            if len(p) < 2 or not np.isfinite(p).all():
                raise ValueError("Each drug needs at least two finite study tests")
            rows.append(
                {
                    "pool": pool,
                    "margin": margin,
                    "drug": drug,
                    "trials": len(p),
                    "second_p": p[1],
                    "replication_p": min(1.0, (len(p) - 1) * p[1]),
                }
            )
    frame = pd.DataFrame(rows)
    frame["holm_p"] = frame.groupby(["pool", "margin"]).replication_p.transform(
        lambda p: multipletests(p, method="holm")[1]
    )
    frame["replicated"] = frame.holm_p <= 0.025
    return frame


def score(evidence):
    f = pd.read_csv(ROOT / "predictions.csv")
    ev = evidence[evidence.panel != "anchor"]
    keys = ["drug", "trial", "panel", "margin"]
    if set(map(tuple, f[keys].to_numpy())) != set(map(tuple, ev[keys].to_numpy())):
        raise ValueError("Missing or extraneous forecast outcome")
    v = f.merge(ev, on=keys, validate="many_to_one")
    if not np.allclose(v.trial_se, v.se, rtol=1e-12, atol=0):
        raise ValueError("Evaluation precision differs from the forecast design")
    p = v.probability.to_numpy()
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Invalid predicted probability")
    y = v.normal_success
    v["brier"] = (p - y) ** 2
    v["log_loss"] = -np.log(np.maximum(np.where(y, p, 1 - p), np.finfo(float).tiny))
    keep = keys + [
        "heterogeneity_in_anchor_se",
        "method",
        "probability",
        "normal_success",
        "lower_limit_success",
        "brier",
        "log_loss",
    ]
    save("validation", v[keep])
    by = ["panel", "margin", "heterogeneity_in_anchor_se", "method"]
    losses = ["brier", "log_loss"]
    programs = v.groupby(by + ["drug"], as_index=False)[losses].mean()
    save("performance", programs.groupby(by, as_index=False)[losses].mean())
    primary = programs.query(
        'panel=="original" and margin==0 and heterogeneity_in_anchor_se==0'
    )
    rows = []
    for omit in ["none", *sorted(primary.drug.unique())]:
        active = primary if omit == "none" else primary[primary.drug != omit]
        avg = active.groupby("method")[losses].mean()
        for ref in ["same drug", "Gaussian", "empirical", "zero"]:
            delta = avg.loc["primary"] - avg.loc[ref]
            rows.append(
                {
                    "omitted": omit,
                    "reference": ref,
                    "brier_change": delta.brier,
                    "log_loss_change": delta.log_loss,
                    "better_on_both": bool((delta < 0).all()),
                }
            )
    save("benchmark", pd.DataFrame(rows))


if __name__ == "__main__":
    evidence = study_evidence(trials())
    save("evidence", evidence)
    save("replication", replication(evidence))
    score(evidence)
