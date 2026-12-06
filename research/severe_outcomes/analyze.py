"""Estimate nested clinical risks with and without local counts of the broader event."""

import argparse
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, norm
from train import ARMS, FORMULATION, MODES, ROOT, fit, source

sys.path.append(str(ROOT.parent))
from dose_retention.evaluate import mover

GRID = (0, 0.25, 0.5, 0.75, 1)


def save(name, rows):
    pd.DataFrame(rows).to_csv(ROOT / (name + ".csv"), index=False, float_format="%.15g")


def target_counts(filename, columns):
    rows = pd.read_csv(ROOT / filename).set_index("arm")
    if not rows.index.is_unique or set(rows.index) != set(ARMS):
        raise ValueError(f"Expected both target arms in {filename}")
    values = rows.loc[list(ARMS), columns].to_numpy()
    if values.dtype.kind not in "iu" or np.any(values < 0):
        raise ValueError("Expected nonnegative participant counts")
    return values.T


def bernoulli_loss(p):
    # Score impossible predictions at a finite logarithmic floor.
    return -np.log(np.maximum(1e-12, p)), -np.log(np.maximum(1e-12, 1 - p))


def choose_pooling(s, b):
    rows = []
    for weight in GRID:
        loss = 0.0
        for positives, total in zip(s, b):
            for label, n in [(1, positives), (0, total - positives)]:
                if n == 0:
                    continue
                own = (positives - label + 0.5) / total
                pooled = (sum(s) - label + 0.5) / sum(b)
                p = (1 - weight) * own + weight * pooled
                pos, neg = bernoulli_loss(p)
                loss += n * (pos if label else neg)
        rows.append({"pooled_weight": weight, "loo_log_loss": loss / sum(b)})
    selected = min(rows, key=lambda x: (x["loo_log_loss"], -x["pooled_weight"]))
    for row in rows:
        row["selected"] = row is selected
    save("pooling", rows)
    return selected["pooled_weight"]


def freeze():
    n, b, s = np.array(list(source().values())).T
    weight = choose_pooling(s, b)
    arm = (s + 0.5) / (b + 1)
    pool = (s.sum() + 0.5) / (b.sum() + 1)
    fractions = {
        "observed arm": s / b,
        "smoothed arm": arm,
        "pooled": np.repeat(pool, 2),
        "learned shrinkage": (1 - weight) * arm + weight * pool,
    }
    direct = {}
    draws = []
    for setting in FORMULATION["variants"]:
        for mode in MODES:
            rates = []
            for group in ARMS:
                events = []
                for seed in FORMULATION["seeds"]:
                    raw = fit(mode, group, setting, seed, True) * 4096
                    if raw != round(raw) or not 0 <= raw <= 4096:
                        raise ValueError("Non-binomial model output")
                    events.append(int(raw))
                    draws.append(
                        {
                            "setting": setting,
                            "mode": mode,
                            "arm": group,
                            "seed": seed,
                            "positive": int(raw),
                            "draws": 4096,
                        }
                    )
                rates.append((sum(events) + 0.5) / (len(events) * 4096 + 1))
            if mode == "direct":
                direct["direct " + setting] = rates
            else:
                fractions["conditional " + setting] = np.array(rates)
    save("draws", draws)
    save(
        "fractions", [{"method": k, **dict(zip(ARMS, v))} for k, v in fractions.items()]
    )
    forecasts = {k: v * (b / n) for k, v in fractions.items()}
    forecasts.update(direct)
    save(
        "source_only",
        [{"method": k, **dict(zip(ARMS, v))} for k, v in forecasts.items()],
    )


def update():
    n, b = target_counts("target_broader.csv", ["participants", "any_event"])
    if np.any((b > n) | (n == 0)):
        raise ValueError("Invalid broader event counts")
    fractions = pd.read_csv(ROOT / "fractions.csv")
    forecasts = fractions.copy()
    forecasts[list(ARMS)] = fractions[list(ARMS)].to_numpy() * b / n
    save("updated", forecasts)


def score():
    n, b, s = np.array(list(source().values())).T
    nt, bt = target_counts("target_broader.csv", ["participants", "any_event"])
    (st,) = target_counts("target_specific.csv", ["specific_event"])
    if np.any((st > bt) | (bt > nt) | (bt < 2)):
        raise ValueError("Invalid nested target outcomes")
    clinical = []
    for study, tot, broad, spec in [("source", n, b, s), ("target", nt, bt, st)]:
        for name, y, den in [
            ("broader", broad, tot),
            ("specific", spec, tot),
            ("specific among affected", spec, broad),
        ]:
            risk = y / den
            ci = np.array(
                [
                    binomtest(int(x), int(m)).proportion_ci(method="wilson")
                    for x, m in zip(y, den)
                ]
            )
            lo, hi = mover(np.array([1, -1]), risk, ci)
            clinical.append(
                {
                    "study": study,
                    "outcome": name,
                    "active_count": y[0],
                    "active_total": den[0],
                    "control_count": y[1],
                    "control_total": den[1],
                    "difference": risk[0] - risk[1],
                    "lower95": lo,
                    "upper95": hi,
                }
            )
    save("clinical", clinical)
    # Symmetric decomposition of the between-trial difference in the nested event's absolute risk.
    parent_old, parent_new = b / n, bt / nt
    fraction_old, fraction_new = s / b, st / bt
    parent_change = (parent_new - parent_old) * (fraction_new + fraction_old) / 2
    severity_change = (fraction_new - fraction_old) * (parent_new + parent_old) / 2
    components = []
    for arm, indices in zip([*ARMS, "active minus control"], [(1, 0), (0, 1), (1, -1)]):
        w = np.array(indices)
        components.append(
            {
                "arm": arm,
                "broader_frequency": w @ parent_change,
                "specific_fraction": w @ severity_change,
                "total": w @ (st / nt - s / n),
            }
        )
    save("decomposition", components)
    fraction = pd.read_csv(ROOT / "fractions.csv").set_index("method")
    target_risk = st / nt
    affected_risk = st / bt
    scores = []
    for info, file in [
        ("source only", "source_only"),
        ("target broader counts", "updated"),
    ]:
        for row in pd.read_csv(ROOT / (file + ".csv")).itertuples():
            predicted = np.array([row.active, row.control])
            if not np.all((0 <= predicted) & (predicted <= 1)):
                raise ValueError("Invalid risks")
            pos, neg = bernoulli_loss(predicted)
            record = {
                "information": info,
                "method": row.method,
                "active": row.active,
                "control": row.control,
                "risk_difference": row.active - row.control,
                "difference_error_pp": 100
                * abs((row.active - row.control) - (target_risk[0] - target_risk[1])),
                "population_loss": (target_risk * pos + (1 - target_risk) * neg).mean(),
                "affected_loss": None,
            }
            if info == "target broader counts":
                q = fraction.loc[row.method, list(ARMS)].to_numpy(float)
                pos, neg = bernoulli_loss(q)
                record["affected_loss"] = (
                    affected_risk * pos + (1 - affected_risk) * neg
                ).mean()
            scores.append(record)
    save("scores", scores)
    indexed = (
        pd.DataFrame(scores)
        .query('information=="target broader counts"')
        .set_index("method")
    )
    results = []
    for setting in FORMULATION["variants"]:
        name = "conditional " + setting
        for ref in ["smoothed arm", "learned shrinkage"]:
            a, b0 = [
                bernoulli_loss(fraction.loc[x, list(ARMS)].to_numpy(float))
                for x in [name, ref]
            ]
            dp, dn = np.subtract(a, b0)
            delta = (affected_risk * dp + (1 - affected_risk) * dn).mean()
            width = (
                norm.ppf(0.975)
                * 0.5
                * np.sqrt(
                    np.sum(
                        (dp - dn) ** 2 * affected_risk * (1 - affected_risk) / (bt - 1)
                    )
                )
            )
            error = (
                indexed.loc[name, "difference_error_pp"]
                - indexed.loc[ref, "difference_error_pp"]
            )
            results.append(
                {
                    "method": name,
                    "reference": ref,
                    "error_change_pp": error,
                    "loss_change": delta,
                    "lower95": delta - width,
                    "upper95": delta + width,
                    "passes": bool(error < 0 and delta + width < 0),
                }
            )
    save("comparisons", results)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("step", choices=["freeze", "update", "score"])
    {"freeze": freeze, "update": update, "score": score}[cli.parse_args().step]()
