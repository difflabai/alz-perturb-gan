"""Read frozen fits and generate both-arm forecasts using training outcomes only."""

import argparse
import hashlib
from itertools import product

import numpy as np
import pandas as pd
from fit import COLUMNS, HERE, STEPS, TRIAL, dataset, filename


def table(rows, name, write):
    df = pd.DataFrame(rows)
    data = df.to_csv(index=False, float_format="%.10g", lineterminator="\n")
    path = HERE / name
    if write:
        path.write_text(data)
    elif path.read_text() != data:
        raise ValueError(f"Replay differs for {name}")
    return df


def maintained(x):
    return (x[:, 1:] >= 0).all(axis=1)


def read_draws(path, source_hash, archived=False):
    with np.load(path) as saved:
        prefix = "standard_draws_" if archived else "draws_"
        assert (
            str(saved["source_sha256" if archived else "train_sha256"]) == source_hash
        )
        return {
            step: saved[f"{prefix}{step}"].astype(float) * saved["sd"] + saved["mean"]
            for step in STEPS
            if f"{prefix}{step}" in saved
        }


def load_draws(case, fold, variant, seed, source_hash):
    if case == "clinical":
        path = TRIAL / "weights" / f"fold{fold}-{variant}-{seed}.npz"
        shared = read_draws(path, source_hash, archived=True)
    else:
        shared = read_draws(filename(case, fold, "shared", variant, seed), source_hash)
    arms = [
        read_draws(filename(case, fold, arm, variant, seed), source_hash)
        for arm in ["0", "1"]
    ]
    separate = {step: np.concatenate([a[step] for a in arms], axis=0) for step in STEPS}
    return shared, separate


def record_contrast(rows, case, fold, method, variant, seed, step, arms, template_sd):
    """Use raw scores for binary status and original participant SDs for mean contrasts."""
    means = np.array([a.mean(axis=0) for a in arms])
    probs = np.array([maintained(a).mean() for a in arms])
    row = {
        "case": case,
        "fold": fold,
        "method": method,
        "setting": variant,
        "seed": seed,
        "updates": step,
    }
    for i, name in enumerate(COLUMNS):
        row[f"{name}_contrast_sd"] = (means[1, i] - means[0, i]) / template_sd[i]
        row[f"{name}_difference_points"] = means[1, i] - means[0, i]
    row.update(
        prob_arm0=probs[0],
        prob_arm1=probs[1],
        probability_difference=probs[1] - probs[0],
    )
    rows.append(row)


def estimate(draws, early):
    selected = draws
    if pd.notna(early):
        ix = np.argsort(np.abs(draws[:, 0] - early), kind="stable")[: len(draws) // 4]
        selected = draws[ix]
    return maintained(selected).mean()


def forecast(write):
    contrasts, conditional = [], []
    for case, fold in [("positive", 0), ("sham", 0)] + [
        ("clinical", i) for i in range(3)
    ]:
        train = TRIAL / f"train_{fold}.csv"
        source_hash = hashlib.sha256(train.read_bytes()).hexdigest()
        raw, labels, template_sd = dataset(case, fold)
        real = [raw[labels == k] for k in [0, 1]]
        record_contrast(
            contrasts, case, fold, "empirical", "reference", 0, 0, real, template_sd
        )
        if case == "clinical":
            test = pd.read_csv(TRIAL / f"inputs_{fold}.csv")
            frame = pd.read_csv(train)
            assert set(test.key).isdisjoint(frame.key)
            for r in test.itertuples():
                for arm in [0, 1]:
                    for name, source in [
                        ("pooled_frequency", frame),
                        ("arm_frequency", frame[frame.arm == arm]),
                    ]:
                        late = source.dropna(subset=COLUMNS[1:])[COLUMNS[1:]].to_numpy()
                        conditional.append(
                            (
                                r.key,
                                fold,
                                r.arm,
                                arm,
                                name,
                                "reference",
                                0,
                                0,
                                (late >= 0).all(axis=1).mean(),
                            )
                        )
        for variant, seed in product(["primary", "challenger"], [22, 251]):
            shared, separate = load_draws(case, fold, variant, seed, source_hash)
            by_method = {"shared": shared, "separate": separate}
            if case == "clinical":
                means = np.stack([a.mean(axis=0) for a in real])
                corrected = {}
                for step, a in shared.items():
                    delta = means - a.mean(axis=1)
                    delta[:, 0] = 0
                    corrected[step] = a + delta[:, None, :]
                by_method["arm_mean_corrected"] = corrected
            for method, runs in by_method.items():
                for step, a in runs.items():
                    record_contrast(
                        contrasts,
                        case,
                        fold,
                        method,
                        variant,
                        seed,
                        step,
                        a,
                        template_sd,
                    )
                    if case == "clinical":
                        for r in test.itertuples():
                            for arm in [0, 1]:
                                conditional.append(
                                    (
                                        r.key,
                                        fold,
                                        r.arm,
                                        arm,
                                        method,
                                        variant,
                                        seed,
                                        step,
                                        estimate(a[arm], r.early_mmse),
                                    )
                                )
    table(contrasts, "arm_contrasts.csv", write)
    names = [
        "key",
        "fold",
        "assigned_arm",
        "forecast_arm",
        "method",
        "setting",
        "seed",
        "updates",
        "probability",
    ]
    seeds = table(
        pd.DataFrame(conditional, columns=names), "seed_predictions.csv", write
    )
    avg = table(
        seeds.groupby(
            [n for n in names[:-1] if n != "seed"], as_index=False
        ).probability.mean(),
        "predictions.csv",
        write,
    )
    # Replaying the parent forecasts checks units, threshold signs and the nearest-draw rule.
    current = avg[(avg.method == "shared") & (avg.assigned_arm == avg.forecast_arm)]
    parent = pd.read_csv(TRIAL / "forecasts.csv").rename(
        columns={"arm": "assigned_arm", "method": "setting"}
    )
    joined = current.merge(
        parent,
        on=["key", "fold", "assigned_arm", "setting", "updates"],
        validate="one_to_one",
    )
    assert len(joined) == len(current) == 28 * 3 * 2
    np.testing.assert_allclose(
        joined.probability, joined.prob_maintenance, atol=1e-9, rtol=0
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    forecast(p.parse_args().write)
