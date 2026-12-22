"""Evaluate frozen forecasts on the preselected trials of one treatment."""

import argparse
import itertools
import math
import statistics

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import matched_evidence_fit as f
    import matched_evidence_trial as t
require_local(f, t)
s, D, P = f.s, f.D, f.P
BASE = ("zero", "origin", "local") + (("identity",) if D == "alz" else ())
PRIMARY = "smooth_3000"
BROKEN = "unpaired_3000"
LIMIT = {"copd": 4, "osteo": 2, "alz": None}[D]
TOL = 1e-10


def scale(value, rate):
    if not math.isfinite(value):
        raise ValueError("Invalid estimate")
    if D != "osteo":
        return value
    if not 0 < rate < 1:
        raise ValueError("Need a placebo fracture risk")
    # expit(logit(control) - benefit on log odds scale)
    r = math.log(rate / (1 - rate)) - value
    p = 1 / (1 + math.exp(-r)) if r >= 0 else math.exp(r) / (1 + math.exp(r))
    return 100 * (rate - p)


def forecast_names(df):
    expected = list(BASE)
    for arm in f.ARMS:
        if arm in ("single", "half"):
            expected.extend(arm + "_" + name for name in BASE)
        for step in f.a.STEPS:
            field = f"{arm}_{step}"
            found = []
            for seed in f.a.SEEDS:
                name = f"{field}_{seed}"
                if name in df:
                    found.append(name)
            if len(found) == 2:
                np.testing.assert_allclose(
                    df[field], df[found].mean(axis=1), rtol=0, atol=TOL
                )
                found.append(field)
            expected.extend(found)
    if set(expected) != {
        n
        for n in df
        if n != "trial" and n != "x" and not n.endswith(("within", "maximum"))
    }:
        raise ValueError("Changed estimators")
    return expected


def grade(obs, df):
    if df.trial.tolist() != [r["id"] for r in obs] or not df.trial.is_unique:
        raise ValueError("Forecast rows moved")
    np.testing.assert_allclose(df.x, [r["x"] for r in obs], rtol=0, atol=1e-12)
    if not all(
        math.isclose(
            scale(r["target"], r["placebo"]), r["effect"], abs_tol=TOL, rel_tol=0
        )
        for r in obs
    ):
        raise ValueError("Scale changed")
    for method in forecast_names(df):
        prefix = (
            method.split("_")[0] + "_"
            if method.startswith(("half_", "single_"))
            else ""
        )
        for r, (raw, within) in zip(
            obs, zip(df[method], df[prefix + "within"], strict=True), strict=True
        ):
            pred = scale(raw, r["placebo"])
            y = r["effect"]
            yield {
                "id": r["id"],
                "trial": r["trial"],
                "main": r["main"],
                "method": method,
                "within": within,
                "x": r["x"],
                "target": r["target"],
                "raw": raw,
                "target_error": abs(r["target"] - raw),
                "actual": y,
                "estimate": pred,
                "error": abs(pred - y),
                "difference": pred - y,
                "hit": y >= LIMIT if LIMIT else "",
                "flag": pred >= LIMIT if LIMIT else "",
            }


def ordering(rows):
    n = ties = right = 0
    for a, b in itertools.combinations(rows, 2):
        x = a["actual"] - b["actual"]
        y = a["estimate"] - b["estimate"]
        if abs(x) <= TOL:
            continue
        n += 1
        if abs(y) <= TOL:
            ties += 1
        elif x * y > 0:
            right += 1
    return {
        "pairs": n,
        "correct": right,
        "ties": ties,
        "agreement": (right + ties / 2) / n if n else "",
    }


def results(rows):
    for method in dict.fromkeys(r["method"] for r in rows):
        main = [r for r in rows if r["main"] == "yes" and r["method"] == method]
        if len(main) != f.EXPECTED[1] or len({r["trial"] for r in main}) != len(main):
            raise ValueError("Overlapping or missing comparisons")
        for omit in ["", *(r["id"] for r in main)]:
            g = [r for r in main if r["id"] != omit]

            def mean(k, g=g):
                return statistics.mean(r[k] for r in g)

            yield dict(
                method=method,
                omit=omit,
                trials=len(g),
                within=sum(r["within"] for r in g),
                mae=mean("error"),
                bias=mean("difference"),
                target_mae=mean("target_error"),
                **ordering(g),
                correct_direction=sum(
                    np.sign(r["estimate"]) == np.sign(r["actual"]) for r in g
                ),
                hits=sum(r["hit"] for r in g) if LIMIT else "",
                flags=sum(r["flag"] for r in g) if LIMIT else "",
                caught=sum(r["flag"] and r["hit"] for r in g) if LIMIT else "",
            )


def decide(scores):
    for omit in dict.fromkeys(r["omit"] for r in scores):
        errors = {r["method"]: r["mae"] for r in scores if r["omit"] == omit}
        best = min(BASE, key=errors.get)
        y = errors[best]
        controls = [PRIMARY, BROKEN, *(f"{PRIMARY}_{n}" for n in f.a.SEEDS)]
        ok = all(v in errors for v in controls)
        passes = ok and errors[PRIMARY] + TOL < min(y, errors[BROKEN])
        yield {
            "omit": omit,
            "best": best,
            "baseline": y,
            "primary": errors.get(PRIMARY, ""),
            "broken": errors.get(BROKEN, ""),
            "status": "ok" if ok else "incomplete",
            "gain": (y - errors[PRIMARY] if PRIMARY in errors else ""),
            "both_seeds": all(errors.get(k, math.inf) + TOL < y for k in controls[2:]),
            "beats_both": passes,
        }


def verdict(rows):
    if rows[0]["omit"] != "" or len(rows) != f.EXPECTED[1] + 1:
        raise ValueError("Missing deletion check")
    main = rows[0]
    return {
        "complete": main["status"] == "ok",
        "better": main["beats_both"],
        "each_seed": main["both_seeds"],
        "kept_after_deletion": all(r["beats_both"] for r in rows[1:]),
        "qualifies": main["both_seeds"] and all(r["beats_both"] for r in rows),
    }


def replay():
    if D != "alz":
        raise ValueError("Wrong panel")
    lookup = {
        "Long": "NCT00679627-1",
        "Japan16": "NCT00814801-1",
        "Japan24": "NCT00814801-2",
    }
    path = f.HERE / "dad"
    old = f.a.read(path / "forecasts.csv")
    old_runs = f.a.read(path / "runs.csv")
    new = f.a.read(P / "guesses.csv")
    for arm in ("smooth", "plain", "unpaired"):
        for seed in f.a.SEEDS:
            for c in f.read_fit(f.MODEL, arm, seed)["checkpoints"]:
                step = c["step"]
                ob = old[
                    (old.method == arm) & (old.step == step) & (old.seed == seed)
                ].set_index("trial")
                nb = new[
                    (new.arm == arm) & (new.step == step) & (new.seed == seed)
                ].set_index("trial")
                r = old_runs[
                    (old_runs.method == arm)
                    & (old_runs.step == step)
                    & (old_runs.seed == seed)
                ]
                if len(r) != 1 or not ob.index.is_unique or not nb.index.is_unique:
                    raise ValueError("Earlier panel mismatch")
                for i, k in lookup.items():
                    yield {
                        "arm": arm,
                        "seed": seed,
                        "step": step,
                        "id": i,
                        "earlier": k,
                        "identical_draws": c["draws"] == r.draw_sha256.item(),
                        "difference": nb.at[i, "pred"] - ob.at[k, "pred"],
                    }


def requery(q):
    # Extra questions after inspection. Always use the original training sample and saved weights.
    _, _, m, _, sd, _ = f.training("smooth")
    q = pd.DataFrame({"trial": list(q), "x": list(q.values())}).assign(
        key=f.KEY, drug=f.DRUG
    )[f.KEYS]
    base = (
        f.a.simple(m, q)[["zero", "origin", "local"]]
        - f.a.simple(m, q.assign(x=-q.x))[["zero", "origin", "local"]]
    ) / 2
    if D == "alz":
        base["identity"] = q.x
    pairs = []
    for seed in f.a.SEEDS:
        fit = f.read_fit(f.MODEL, "smooth", seed)
        if fit["status"] == "ok":
            g = f.restore(f.MODEL, "smooth", seed, fit["checkpoints"][-1])
            pairs.append(f.previous.predict(q, g, sd).pred)
    if len(pairs) == 2:
        base[PRIMARY] = sum(pairs) / 2
    return pd.concat([q[["trial", "x"]], base], axis=1)


def sensitivity():
    if D == "osteo":
        return
    extra = {
        "copd": {
            "GLOW2-week26": (134, 3.38),
            "GLOW2-week52-rounded": (109, 3.31),
            "GOLDEN3-25-registry": (96.1, 3.406),
            "GOLDEN3-50-registry": (103.6, 1.519),
            "GOLDEN4-25-registry": (81.0, 3.087),
            "GOLDEN4-50-registry": (73.6, 3.687),
        },
        "alz": {
            "Japan16-rounded": (1.48 * 100 / 70, 1.8),
            "Japan24-rounded": (2.56 * 100 / 70, 0.6),
            "USA-unadjusted": (3.9 * 100 / 70, -0.1),
            "INT-unadjusted": (3.1 * 100 / 70, 2.5),
        },
    }[D]
    for r in requery({k: x for k, (x, _) in extra.items()}).to_dict("records"):
        y = extra[r["trial"]][1]
        for k, x in r.items():
            if k not in ("trial", "x"):
                yield {
                    "id": r["trial"],
                    "method": k,
                    "x": r["x"],
                    "actual": y,
                    "estimate": x,
                    "error": abs(y - x),
                }


def evaluate(check):
    f.setup()
    df = f.locked()
    obs = t.compute(True)["observed"]
    rows = list(grade(obs, df))
    scores = list(results(rows))
    decisions = list(decide(scores))
    out = {"errors": rows, "summary": scores, "comparisons": decisions}
    if D != "osteo":
        out["extra"] = list(sensitivity())
    if D == "alz":
        out["replay"] = list(replay())
    for k, v in out.items():
        s.save(P / (k + ".csv"), v, check)
    verdicts = verdict(decisions)
    s.store_json(
        P / "evaluation.json",
        {
            "result": verdicts,
            "inputs": [s.digest(k) for k in (f.LOCK, P / "observations.json")],
            "outputs": {k: s.digest(P / (k + ".csv")) for k in out},
        },
        check,
    )
    print(D, verdicts, flush=True)
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    evaluate(args.check)
