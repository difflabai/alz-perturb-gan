"""Join verified decisions to observed shortfalls, then bootstrap whole units."""

import argparse
from dataclasses import dataclass

import numpy as np
import pandas as pd

from freeze import FINAL, frozen, table
from participants import studies

NBOOT = 5000


def draws(block, arm, rng, n=NBOOT):
    """Rows are resamples, columns are people. Row zero is the original sample."""
    w = np.ones((n + 1, len(block)), dtype=np.int32)
    for value in sorted(set(arm)):
        idx = arm == value
        units, index = np.unique(block[idx], return_inverse=True)
        if set(units) & set(block[~idx]):
            raise ValueError("An arm splits resampling units")
        c = len(units)
        w[1:, idx] = rng.multinomial(c, np.ones(c) / c, size=n)[:, index]
    return w


def budgets(w, arm, separate=False):
    k = (w.sum(axis=1) + 2) // 3
    if not separate:
        return [(np.ones(len(arm), bool), k)]
    # Integer largest remainders. Resolve an exact tie with the smaller arm code.
    total = w.sum(axis=1)
    base = np.column_stack([w[:, arm == a].sum(axis=1) for a in [0, 1]])
    if not np.array_equal(base.sum(axis=1), total):
        raise ValueError("Expected two arms")
    slots = (base * k[:, None]) // total[:, None]
    rem = (base * k[:, None]) % total[:, None]
    extra = k - slots.sum(axis=1)
    slots[np.arange(len(k)), rem.argmax(axis=1)] += extra
    if (slots > base).any() or not np.array_equal(slots.sum(axis=1), k):
        raise ValueError("Arm budget")
    return [(arm == a, slots[:, a]) for a in [0, 1]]


def captured(y, p, key, w, slots):
    """Uniform random choice inside a tied boundary. Use multiplicities in resamples."""
    order = np.lexsort((key, -p))
    ranked = w[:, order]
    taken = np.minimum(np.cumsum(ranked, axis=1), slots[:, None])
    count = np.diff(taken, axis=1, prepend=0)
    hits = count @ y[order]
    # Aggregate each distinct probability before taking the marginal group.
    starts = np.r_[0, np.flatnonzero(np.diff(p[order])) + 1]
    groups = np.add.reduceat(ranked, starts, axis=1)
    events = np.add.reduceat(ranked * y[order], starts, axis=1)
    calls = np.diff(
        np.minimum(np.cumsum(groups, axis=1), slots[:, None]), axis=1, prepend=0
    )
    expected = (events * calls / np.maximum(groups, 1)).sum(axis=1)
    fewest = np.maximum(calls - (groups - events), 0).sum(axis=1)
    most = np.minimum(calls, events).sum(axis=1)
    if np.any((hits < fewest) | (hits > most) | (calls.sum(1) != slots)):
        raise ValueError("Invalid call allocation")
    return hits, expected, fewest, most


@dataclass
class Result:
    n: np.ndarray
    calls: np.ndarray
    total: np.ndarray
    hits: np.ndarray
    expected: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    lottery: np.ndarray
    predicted: np.ndarray
    sq: np.ndarray
    loss: np.ndarray
    concordant: float
    pairs: int

    def plus(self, other):
        return Result(**{k: v + getattr(other, k) for k, v in vars(self).items()})

    def summary(self):
        return {
            "n": int(self.n[0]),
            "shortfalls": int(self.total[0]),
            "calls": int(self.calls[0]),
            "reached": int(self.hits[0]),
            "missed": int(self.total[0] - self.hits[0]),
            "reached_tie_average": self.expected[0],
            "tie_min": int(self.lower[0]),
            "tie_max": int(self.upper[0]),
            "random_expected": self.lottery[0],
            "yield_tie_average": self.expected[0] / self.calls[0],
            "brier": self.sq[0] / self.n[0],
            "log_loss": self.loss[0] / self.n[0],
            "predicted": self.predicted[0] / self.n[0],
            "observed": self.total[0] / self.n[0],
            "calibration_gap": (self.predicted[0] - self.total[0]) / self.n[0],
            "pairs": self.pairs,
            "within_fold_auc": (self.concordant / self.pairs) if self.pairs else np.nan,
        }


def measure(y, p, key, arm, w, separate):
    if not (set(y) <= {0, 1} and np.isfinite(p).all() and np.all((p > 0) & (p < 1))):
        raise ValueError("Invalid input")
    calls = hits = expected = fewest = most = lottery = concordant = pairs = 0
    for idx, slots in budgets(w, arm, separate):
        weight = w[:, idx]
        yy, pp = y[idx], p[idx]
        a, b, c, d = captured(yy, pp, key[idx], weight, slots)
        calls += slots
        hits += a
        expected += b
        fewest += c
        most += d
        lottery += slots * (weight @ yy) / np.maximum(weight.sum(axis=1), 1)
        delta = pp[yy == 1, None] - pp[None, yy == 0]
        pairs += delta.size
        concordant += float((delta > 0).sum() + 0.5 * (delta == 0).sum())
    return Result(
        w.sum(axis=1),
        calls,
        w @ y,
        hits,
        expected,
        fewest,
        most,
        lottery,
        w @ p,
        w @ np.square(p - y),
        w @ (-y * np.log(p) - (1 - y) * np.log1p(-p)),
        concordant,
        pairs,
    )


def differences(base, model):
    out = {}
    for metric, x in {
        "yield_gain": (model.expected - base.expected) / model.calls,
        "brier_gain": (base.sq - model.sq) / model.n,
        "log_gain": (base.loss - model.loss) / model.n,
    }.items():
        lo, hi = np.quantile(x[1:], [0.025, 0.975])
        out.update({metric: x[0], metric + "_lo": lo, metric + "_hi": hi})
    return out


def summarize(study, size, separate, rng):
    meta = {
        "study": study.disease,
        "size": size,
        "budget": "within_arm" if separate else "overall",
    }
    scores = []
    aggregate = {}
    by_fold = {}
    for fold in sorted(set(study.fold)):
        p = frozen(study, fold, size)
        held = study.fold == fold
        y, key = study.outcome[held], study.key[held]
        arm = study.arm[held]
        w = draws(study.block[held], arm, rng)
        for method, prob in p.items():
            res = measure(y, prob, key, arm, w, separate)
            scores.append({**meta, "held": fold, "model": method, **res.summary()})
            aggregate[method] = (
                aggregate[method].plus(res) if method in aggregate else res
            )
            by_fold.setdefault(fold, {})[method] = res
    for method, res in aggregate.items():
        scores.append({**meta, "held": "all", "model": method, **res.summary()})
    main = aggregate[FINAL]
    contrasts = []
    for method, res in aggregate.items():
        if method.startswith(("primary_", "challenger_")):
            continue
        pair = differences(res, main)
        positive = all(
            m[FINAL].expected[0] > m[method].expected[0] for m in by_fold.values()
        )
        passes = (
            pair["yield_gain"] >= 0.1 - 1e-12
            and pair["yield_gain_lo"] > 0
            and pair["brier_gain"] > 0
            and pair["brier_gain_lo"] > 0
            and pair["log_gain"] > 0
            and main.expected[0] > main.lottery[0]
            and (study.disease == "copd" or positive)
        )
        contrasts.append(
            {
                **meta,
                "compared_to": method,
                **pair,
                "more_in_each_fold": int(positive),
                "meets_pair_criteria": int(passes),
            }
        )
    return scores, contrasts


def verify_baselines(t):
    # PR 90, including the historical arbitrary tie-break for the flat predictor.
    first = t[(t.study == "alz") & (t["size"] == "full") & (t.held == "1")].set_index(
        "model"
    )
    for key, loss, hits in [
        ("fraction", 0.240247222222222, 19),
        ("kernel", 0.271737414915788, 24),
        ("logistic", 0.227289214299918, 25),
    ]:
        if (
            abs(first.loc[key, "brier"] - loss) > 1e-8
            or first.loc[key, "reached"] != hits
        ):
            raise ValueError("ALZ simple comparisons changed")
    old = t[
        (t.study == "osteo") & (t["size"] == "full") & (t.model == "tuned_six")
    ].set_index("held")
    for country, auc in [("BY", 0.7774024024), ("LT", 0.80273597811)]:
        if abs(old.loc[country, "within_fold_auc"] - auc) > 1e-8:
            raise ValueError("Osteoporosis comparator changed")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    scores = []
    comparisons = []
    for i, study in enumerate(studies().values()):
        for size in ("full", "half"):
            for separate in [False, True] if study.disease == "copd" else [False]:
                s, c = summarize(
                    study, size, separate, np.random.default_rng(121200 + i)
                )
                scores.extend(s)
                comparisons.extend(c)
    df = pd.DataFrame(scores)
    verify_baselines(df)
    table("review", df, args.write)
    contrast = pd.DataFrame(comparisons)
    table("comparisons", contrast, args.write)
    for disease, g in contrast[contrast["size"] == "full"].groupby("study"):
        print(disease, "passes", bool(g.meets_pair_criteria.all()))


if __name__ == "__main__":
    main()
