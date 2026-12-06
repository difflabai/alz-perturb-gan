"""Freeze all combination forecasts from the three single-regimen inputs."""

import json

import numpy as np
import pandas as pd
from regimen import ARMS, FORMULATION, ROOT, fit

COLS = [f"p{i}" for i in range(4)]


def design():
    spec = json.loads((ROOT / "design.json").read_text())
    allowed = ~np.isin(np.arange(4), spec["unused"])
    event = np.isin(np.arange(4), spec["primary"])
    if not event.any() or (event & ~allowed).any() or len(spec["states"]) != 4:
        raise ValueError("Invalid outcome categories")
    return spec, allowed, event


def counts(arm):
    rows = pd.read_csv(ROOT / f"{arm}.csv", keep_default_na=False)
    expected = pd.MultiIndex.from_product(
        [[arm], ["no", "yes"], ["no", "yes"]], names=["arm", "first", "second"]
    )
    values = rows.set_index(expected.names).people
    if not values.index.is_unique or set(values.index) != set(expected):
        raise ValueError(f"Incomplete or repeated categories in {arm}")
    values = values.reindex(expected).to_numpy()
    if values.dtype.kind not in "iu" or np.any(values < 0) or values.sum() == 0:
        raise ValueError(f"Invalid patient counts in {arm}")
    return values


def simplex(raw):
    """Euclidean projection onto the unit simplex."""
    descending = np.sort(raw)[::-1]
    shifts = (np.cumsum(descending) - 1) / np.arange(1, len(raw) + 1)
    cutoff = shifts[descending > shifts][-1]
    return np.maximum(raw - cutoff, 0)


def rules(p):
    neither, first, second = p
    ratios = first * second / neither
    return {
        "additive": simplex(first + second - neither),
        "multiplicative odds": ratios / ratios.sum(),
    }


def freeze():
    _, allowed, event = design()
    predictions, diagnostics = [], []
    for source in ["empirical", *FORMULATION["variants"]]:
        probabilities = []
        for arm in ARMS:
            if source == "empirical":
                cell = counts(arm)
                if cell[~allowed].any():
                    raise ValueError("Patient in structurally impossible category")
            else:
                cell = np.zeros(4, dtype=int)
                for seed in FORMULATION["seeds"]:
                    _, info = fit(arm, source, seed, replay=True)
                    sample = np.asarray(info["pattern_counts"])
                    if sample.shape != (4,) or sample.sum() != 4096:
                        raise ValueError("Incomplete checkpoint replay")
                    cell += sample
                    diagnostics.append(
                        {
                            "arm": arm,
                            "source": source,
                            "seed": seed,
                            **dict(zip(COLS, sample)),
                            "invalid_draws": sample[~allowed].sum(),
                        }
                    )
            positive = cell[allowed] + 0.5
            probabilities.append(positive / positive.sum())
        neither, first, second = probabilities
        methods = rules(probabilities)
        if source == "empirical":
            methods.update(
                {
                    "neither": neither,
                    "first alone": first,
                    "second alone": second,
                    "mean of single agents": (first + second) / 2,
                }
            )
        for method, p in methods.items():
            full = np.zeros(4)
            full[allowed] = p
            if not np.isclose(full.sum(), 1) or np.any(full < 0):
                raise ValueError("Invalid probability distribution")
            predictions.append(
                {
                    "source": source,
                    "rule": method,
                    **dict(zip(COLS, full)),
                    "primary_risk": full[event].sum(),
                }
            )
    pd.DataFrame(diagnostics).to_csv(ROOT / "draws.csv", index=False)
    pd.DataFrame(predictions).to_csv(
        ROOT / "frozen.csv", index=False, float_format="%.15g"
    )


if __name__ == "__main__":
    freeze()
