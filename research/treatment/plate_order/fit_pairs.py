"""Learn to order drugs on the same lab plates. No patient decisions."""

import os
import sys

import numpy as np
import pandas as pd

from matched import (
    ARCHIVE,
    HERE,
    LINE,
    LOW,
    NEW,
    ROOT,
    TENS,
    UNIT,
    common,
    e,
    inventory,
    level_weights,
    load_plates,
    margins,
    round_dir,
    save,
    source,
    tables,
)

SEEDS = (22, 251)


def transformations(task, v):
    out = v.copy()
    if task == TENS:
        out[[6, 8, 15]] = out[[5, 7, 14]]
    else:
        out[14] = out[13]
    return out


def remove_other_cells(task, v):
    out = v.copy()
    if task == TENS:
        out[9:] = 0
    else:
        out[3:9] = 0
    return out


def replace_weights(task, w):
    # Transform input coordinates, then bring the resulting weights back to the original basis.
    return transformations(task, np.eye(16)).T @ w


def fit(task, train, cols, layout, plates, propose):
    edges = common(train, layout)
    ix, w = level_weights(train, list(edges))
    y = margins(train, ix, edges.values(), plates)
    goal = np.sign(y).mean(axis=1)
    scale = w.sum(axis=1)
    n = train.iloc[np.unique(ix)].key.nunique()
    features = np.tanh(10 * train[cols].to_numpy(float))
    dx = features[ix[:, 0]] - features[ix[:, 1]]
    ids = train.fold.to_numpy()[ix]
    if np.any(ids[:, 0] != ids[:, 1]) or not set(ids.ravel()) <= set(range(5)):
        raise ValueError("Training fold")
    report = {
        "task": task,
        "drugs": n,
        "families": train.iloc[np.unique(ix)].cluster.nunique(),
        "pairs": len(dx),
        "folds": len(set(ids.ravel())),
    }

    def quality(weights):
        if not np.isfinite(weights).all():
            raise ValueError("Broken weights")
        values = features @ np.atleast_2d(weights).T
        pred = np.sign(values[ix[:, 0]] - values[ix[:, 1]])
        acc = 0.5 + 0.5 * ((goal * scale) @ pred)
        return acc

    def chosen(ws):
        quality_scores = quality(ws)
        return np.argsort(-quality_scores, kind="stable"), quality_scores

    weights = {}
    trace = []
    examples = []

    def screen(name, values, seed, count=1):
        order, scores = chosen(values)
        best = order[0]
        trace.append(
            {
                **report,
                "method": name,
                "seed": seed,
                "vectors": len(values),
                "unique": len(np.unique(values, axis=0)),
                "mean_sd": values.std(0).mean(),
                "best": scores[best],
                "median": np.median(scores),
                "winner": best,
            }
        )
        weights[name] = values[best].copy()
        return values[order[:count]].copy()

    components = np.eye(16)
    weights["Constant"] = np.zeros(16)
    screen("Best input for pairs", components, 0)
    weights["Average for pairs"] = np.ones(16) / 16
    xwt = dx.T * (scale * n)
    weights["Ridge for pairs"] = np.linalg.solve(xwt @ dx + np.eye(16), xwt @ goal)
    failures = []
    for seed, label in zip(SEEDS, NEW, strict=True):
        suffix = " repeat" if seed == 251 else ""
        start = np.random.default_rng(seed).uniform(-1, 1, size=(64, 16))
        elite = screen("Pair search initial" + suffix, start, seed, 24)
        examples.extend(
            {
                "task": task,
                "seed": seed,
                "rank": i + 1,
                **{f"w{j + 1}": a for j, a in enumerate(v)},
            }
            for i, v in enumerate(elite)
        )
        center = elite.mean(axis=0)
        weights["Pair example mean" + suffix] = center
        draw = np.random.default_rng(seed + 13).standard_normal((24, 24))
        screen(
            "Pair Gaussian" + suffix,
            np.clip(center + draw @ (elite - center) / np.sqrt(23), -1, 1),
            seed,
        )
        screen(
            "Pair random" + suffix,
            np.random.default_rng(seed + 14).uniform(-1, 1, size=(24, 16)),
            seed,
        )
        existing = {tuple(v) for v in elite}
        draw_order = np.stack([v for v in start if tuple(v) in existing])
        if draw_order.shape != elite.shape:
            raise ValueError("Different training examples")
        print(e.STUDY, task, seed, flush=True)
        for key, sample in [
            ("", elite),
            (" reversed", elite[::-1].copy()),
            (" draw order", draw_order),
        ]:
            try:
                for step, options in propose(sample, seed):
                    name = label + key + ("" if step == 1200 else " " + str(step))
                    screen(name, options, seed)
            except RuntimeError as error:
                if "Numerical failure at step" not in str(error):
                    raise
                failures.append(
                    {
                        "task": task,
                        "seed": seed,
                        "order": key.strip() or "original",
                        "reason": str(error),
                    }
                )
                continue
            v = weights[label + key]
            weights["Pair measured substitute" + suffix + key] = replace_weights(
                task, v
            )
            weights["Pair without other cells" + suffix + key] = remove_other_cells(
                task, v
            )
            if not np.allclose(
                features @ replace_weights(task, v),
                transformations(task, features.T).T @ v,
                rtol=1e-13,
                atol=1e-13,
            ):
                raise ValueError("Swapped input")
            break
    rows = []
    for method, v in weights.items():
        rows.append(
            {
                **report,
                "method": method,
                "accuracy": quality(v)[0],
                **{f"w{i + 1}": b for i, b in enumerate(v)},
            }
        )
    return pd.DataFrame(rows), trace, failures, examples


def freeze_scores(task, test, cols, methods, weights, check):
    result = test[
        UNIT + ["name", "role", "cluster", "plates", "covered"] + methods
    ].copy()
    x = np.tanh(10 * test[cols].to_numpy(float))
    for method, w in weights.set_index("method").iterrows():
        if method in result:
            raise ValueError("Repeated name")
        result[method] = x @ w[[f"w{i + 1}" for i in range(16)]].to_numpy(float)
    if not np.isfinite(result[result.columns[7:]].to_numpy(float)).all():
        raise ValueError("Non-finite output")
    save("high.csv.gz" if task == TENS else "lower.csv.gz", result, check)
    for group, r in result.groupby("role", sort=True):
        choice = ARCHIVE if group == "history" else task
        candidates = r.sort_values(UNIT).drop_duplicates("key", keep="last")
        raw = candidates.set_index("key").to_dict("index")
        pool = list(result.columns[7:])
        picks = e.pick(raw, pool, raw)
        if any(len(v) != 10 for v in picks.values()) or set(picks) != set(pool):
            raise ValueError("Incomplete choices")
        p = round_dir(choice)
        level = (
            "10 µM"
            if task == TENS
            else "the highest repeated predicted level per drug between 0.01 and 5 µM"
        )
        source = (
            "compounds outside the product lists"
            if choice == ARCHIVE
            else "listed medicines"
        )
        round_info = {
            "title": e.LABEL + " · choosing by paired comparisons (" + choice + ")",
            "endpoint": f"At {level} in {LINE} at 24 hours, the first plate and the other plates together must each clear the existing gene threshold.",
            "design": f"Retrospective. Ten picks from {len(raw)} {source}. Same cell, chemical family exclusions and held material rules. No measurement here demonstrates a treatment effect."
            + (" Every method can see the 10 µM response." if task == LOW else ""),
            "source": "research/treatment/plate_order/PLAN.md",
        }
        e.public(p / "round.json", round_info, check)
        e.public(p / "picks.json", picks, check)
        print(
            e.STUDY,
            choice,
            len(pool),
            len(raw),
            len(set().union(*picks.values())),
            flush=True,
        )


def run(check, refit):
    u = source()
    iv, layout = inventory(u)
    all_weights = []
    trace = []
    failures = []
    names = []
    examples = []
    if refit:
        if os.environ.get("MKL_CBWR") != "COMPATIBLE":
            raise ValueError("Set MKL_CBWR before loading torch")
        sys.path.insert(0, str(ROOT / "repurpose"))
        from release import spec
        from search import propose

        if spec()["recipe"] != "unified_v17":
            raise ValueError("Formulation")
        scores = load_plates(True)
    for task in [TENS, LOW]:
        train, test, cols, methods = tables(task, u, iv)
        names.append({"task": task, **{f"w{i + 1}": c for i, c in enumerate(cols)}})
        if refit:
            weights, logs, errs, sample = fit(
                task, train, cols, layout, scores, propose
            )
            all_weights.append(weights)
            trace += logs
            failures += errs
            examples += sample
        else:
            from matched import read

            weights = read(HERE / "weights.csv")
            weights = weights[weights.task == task]
        freeze_scores(task, test, cols, methods, weights, check)
    save("inputs.csv", pd.DataFrame(names), check)
    if refit:
        save("weights.csv", pd.concat(all_weights, ignore_index=True), check)
        save("curve.csv", pd.DataFrame(trace), check)
        save("examples.csv", pd.DataFrame(examples), check)
        e.public(HERE / "failures.json", failures, check)
        print(e.STUDY, "errors", failures)
    elif not check:
        raise ValueError("Rebuild with --refit")


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--refit", action="store_true")
    p.add_argument("--write", action="store_true")
    a = p.parse_args()
    if a.write and not a.refit:
        p.error("Rebuild with --refit")
    run(not a.write, a.refit)
