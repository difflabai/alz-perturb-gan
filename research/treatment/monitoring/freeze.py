"""Make matched baseline forecasts and freeze hashes before evaluating them."""

import argparse
import os
from hashlib import sha256
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from fit import ARCHIVE_RELEASE, STEPS, VERSION, config, fit, setup
from participants import HERE, cache, digest, standardize, studies

FINAL = "primary_3000"
PENALTIES = (0.01, 0.1, 1.0)


def logistic(x, y, test, penalty=1, tuned=False):
    kwargs = {"tol": 1e-10} if tuned else {}
    model = LogisticRegression(C=penalty, solver="lbfgs", max_iter=2000, **kwargs)
    return model.fit(x, y).predict_proba(test)[:, 1]


def tuned_six(split):
    # Reuse the earlier osteoporosis penalty search with all scaling in each training fold.
    x, q = split.raw()
    loss = np.zeros(len(PENALTIES))
    for i, j in StratifiedKFold(4, shuffle=True, random_state=12062026).split(
        x, split.y
    ):
        base, test = standardize(x[i], x[j])
        for k, c in enumerate(PENALTIES):
            pred = logistic(base, split.y[i], test, c, True)
            loss[k] += np.square(pred - split.y[j]).sum()
    penalty = PENALTIES[np.flatnonzero(loss <= loss.min() + 1e-10)[0]]
    base, test = standardize(x, q)
    return logistic(base, split.y, test, penalty, True)


def simple(split, disease):
    from fit import smooth

    x, q = split.scaled()
    y = split.y
    output = {
        "fraction": np.full(len(q), (y.sum() + 0.5) / (len(y) + 1)),
        "kernel": smooth(x, y, q),
        "logistic": logistic(x, y, q),
    }
    for name in split.panels:
        if name == "main":
            continue
        a, b = split.scaled(name)
        output[name] = logistic(a, y, b)
    if disease == "copd":
        train, test = split.raw()
        arm = np.empty(len(q))
        for a in (0, 1):
            group = y[train[:, 0] == a]
            if not len(group):
                raise ValueError("Unseen arm")
            arm[test[:, 0] == a] = (group.sum() + 0.5) / (len(group) + 1)
        output["program"] = arm
    elif disease == "osteo":
        output["tuned_six"] = tuned_six(split)
    return output


def table(name, df, write=False):
    file = HERE / (name + ".csv")
    data = df.to_csv(index=False, float_format="%.12g", lineterminator="\n")
    if write:
        file.write_text(data)
        file.chmod(0o644)
    elif data != file.read_text():
        raise ValueError("Mismatch in " + name)
    print(name, len(df))


def forecasts(study, fold, size):
    split = study.inputs(fold, size)
    out = simple(split, study.disease)
    logs = []
    cfg = config()
    for variant in cfg["variants"] if size == "full" else ("primary",):
        by_step = {s: [] for s in STEPS}
        for seed in cfg["seeds"]:
            pred, rows = fit(study, fold, size, variant, seed)
            logs.extend(rows)
            for step in STEPS:
                by_step[step].append(pred[step])
        for step, columns in by_step.items():
            out[f"{variant}_{step}"] = np.mean(columns, axis=0)
    if any(
        p.shape != (len(split.test),) or not np.isfinite(p).all() for p in out.values()
    ):
        raise ValueError("Bad forecast")
    return {k: np.clip(p, 0.01, 0.99) for k, p in out.items()}, logs


def local_path(study, fold, size):
    return cache() / f"forecast-{study.disease}-{fold}-{size}.npz"


def receipts(study, fold, size, out):
    keys = study.key[study.fold == fold]
    order = sha256("".join(keys).encode()).hexdigest()
    for k, v in out.items():
        yield {
            "study": study.disease,
            "fold": fold,
            "size": size,
            "model": k,
            "held": len(keys),
            "order_hash": order,
            "probability_hash": digest(v),
        }


def frozen(study, fold, size):
    # Check all predictions and the evaluation order before joining study outcomes.
    with np.load(local_path(study, fold, size), allow_pickle=False) as f:
        pred = {k: f[k] for k in f.files}
    saved = pd.read_csv(HERE / "freeze.csv", dtype={"fold": str})
    rx = saved[
        (saved.study == study.disease) & (saved.fold == fold) & (saved["size"] == size)
    ]
    if rx.to_dict("records") != list(receipts(study, fold, size, pred)):
        raise ValueError("Prediction set or order has changed")
    return pred


def baseline_control(study, fold, split):
    # The published coefficients were trained independently of this script.
    if study.disease != "osteo":
        return
    archive = (
        Path(os.environ["BONE"])
        / "research/treatment/pharmacogenetics/coefficients.csv"
    )
    df = pd.read_csv(archive)
    sel = df[
        (df.design == "external")
        & (df.target == "GROUP")
        & (df.method == "genes")
        & (df.destination == fold)
    ].set_index("feature")
    genes = ["SOST", "PTH", "FGF2", "FDPS", "GGPS1", "LRP5"]
    weights = sel.loc[genes, "coefficient"].to_numpy()
    _, q = split.scaled()
    old = 1 / (1 + np.exp(-(q @ weights + sel.loc["intercept", "coefficient"])))
    np.testing.assert_allclose(old, tuned_six(split), rtol=2e-8, atol=1e-9)


def verify_fits(rows, write):
    releases = set(rows.release)
    if releases == {ARCHIVE_RELEASE}:
        table("fit_checks", rows, False)
        return
    if releases == {"0.18.1"}:
        table("fit_checks_181", rows, False)
        return
    if releases != {VERSION}:
        raise ValueError("Mixed or unrecognized releases")
    old = pd.read_csv(HERE / "fit_checks.csv", dtype=str, keep_default_na=False)
    from io import StringIO

    now = pd.read_csv(
        StringIO(rows.to_csv(index=False, float_format="%.12g")),
        dtype=str,
        keep_default_na=False,
    )
    if set(old.release) != {ARCHIVE_RELEASE}:
        raise ValueError("Unexpected reference release")
    pd.testing.assert_frame_equal(
        now.drop(columns="release"), old.drop(columns="release")
    )
    prior = pd.read_csv(HERE / "fit_checks_181.csv", dtype=str, keep_default_na=False)
    if set(prior.release) != {"0.18.1"}:
        raise ValueError("Unexpected intermediate release")
    pd.testing.assert_frame_equal(
        now.drop(columns="release"), prior.drop(columns="release")
    )
    table("fit_checks_190", rows, write)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--write", action="store_true")
    p.add_argument("--baseline", action="store_true")
    args = p.parse_args()
    setup()
    models = []
    totals = []
    for study in studies().values():
        for fold in sorted(set(study.fold)):
            for size in ["full", "half"]:
                split = study.inputs(fold, size)
                if size == "full":
                    baseline_control(study, fold, split)
                if args.baseline:
                    print(
                        study.disease,
                        fold,
                        size,
                        len(simple(split, study.disease)),
                        flush=True,
                    )
                    continue
                out, rows = forecasts(study, fold, size)
                models.extend(rows)
                totals.extend(receipts(study, fold, size, out))
                path = local_path(study, fold, size)
                if args.write:
                    np.savez_compressed(path, **out)
                else:
                    for method, v in frozen(study, fold, size).items():
                        np.testing.assert_array_equal(out[method], v)
                print("Replayed", study.disease, fold, size, flush=True)
    if args.baseline:
        return
    if len(models) != 162:
        raise ValueError("Expected three checks per fit")
    table("freeze", pd.DataFrame(totals), False)
    verify_fits(pd.DataFrame(models), args.write)


if __name__ == "__main__":
    main()
