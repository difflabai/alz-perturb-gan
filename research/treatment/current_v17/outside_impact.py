"""Display unpooled Alzheimer trial results and assess the influence of trial selection."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from iteration_scope import local_imports, require_local

with local_imports():
    import outside_design as d
    import outside_fit as fit
    import outside_join as j
    from outside_search import OUT, rows, save
require_local(fit, d, j)
AMBAR = "NCT01561053"
SMALL = "NCT00742417"
IG = "NCT01524887"
CARE = "NCT00120874"
ACC = "NCT00752232"
BEX = "NCT01782742"
BI = "NCT02788513"
E = "NCT00235716"
L = "NCT02002819"


def ambar(folder):
    d.frozen(folder)
    r = next(v for v in d.reviewed() if v["trial"] == AMBAR)
    result = []
    for index in [0, 1, 2, 4]:
        ob = dict(r, left=index)
        x, y = [d.readout(folder, ob, k) for k in ("x", "y")]
        if (
            x["left"] != y["left"]
            or x["right"] != y["right"]
            or "Sham" not in y["right"]
            or "14" not in y["time"]
        ):
            raise ValueError("Arms")
        result.append(
            dict(
                trial=AMBAR,
                arm=index,
                regimen=y["left"],
                control=y["right"],
                **{
                    k + "_" + name: z[name]
                    for k, z in [("thinking", x), ("daily", y)]
                    for name in (
                        "left_n",
                        "right_n",
                        "left_value",
                        "right_value",
                        "change",
                    )
                },
            )
        )
    return result


def safety():
    event = rows(OUT / "events.csv")
    flow = rows(OUT / "flow.csv")
    data = []
    for trial, left, right in [
        (AMBAR, 0, 3),
        (AMBAR, 1, 3),
        (AMBAR, 2, 3),
        (E, 0, 3),
        (IG, 0, 2),
    ]:

        def num(t, group, label, trial=trial):
            [r] = [
                s
                for s in t
                if s["arm"] == ("EG" if t is event else "FG") + f"{group:03}"
                and s["measure"] == label
                and s["trial"] == trial
            ]
            return r

        for arm, measure in [(event, "serious"), (flow, "NOT COMPLETED")]:
            a, b = [num(arm, g, measure) for g in (left, right)]
            ns = [
                int(num(arm, g, "STARTED")["people"]) if arm is flow else int(q["n"])
                for g, q in [(left, a), (right, b)]
            ]
            if trial == IG and arm is flow:
                continue
            y, n, z, m = int(a["people"]), ns[0], int(b["people"]), ns[1]
            data.append(
                dict(
                    trial=trial,
                    left=a["title"],
                    right=b["title"],
                    measure=measure,
                    events=y,
                    n=n,
                    events0=z,
                    n0=m,
                    **j.risks(y, n, z, m),
                )
            )
    return data


def query(folder):
    d.frozen(folder)
    r = next(v for v in d.reviewed() if v["trial"] == ACC)
    alt = []
    for name, tr, k in [
        ("78 weeks vs adjuvant", ACC, dict(r, x_row=5, y_row=5, x_n="4|5", y_n="2|5")),
        (
            "78 weeks vs saline",
            ACC,
            dict(r, x_row=5, y_row=5, x_n="4|4", y_n="2|4", right=6),
        ),
        (
            "4 weeks, uncertain scoring",
            BEX,
            dict(
                r,
                trial=BEX,
                drug="bexarotene",
                x_index=3,
                y_index=6,
                x_row=1,
                y_row=1,
                right=1,
                x_n="",
                y_n="",
                x_scale=-100 / 85,
                y_scale=100 / 78,
                x_effect=1,
                y_effect=1,
            ),
        ),
    ]:
        x, y = [d.readout(folder, k, p) for p in ("x", "y")]
        if x["left"] != y["left"] or x["right"] != y["right"]:
            raise ValueError("Mismatch")
        if tr == ACC and not ("78" in x["row"] and "78" in y["row"]):
            raise ValueError("Wrong visit")
        for sign in [1, -1] if tr == BEX else [1]:
            alt.append(
                {
                    "trial": tr,
                    "condition": name + (" (reversed)" if sign < 0 else ""),
                    "left": x["left"],
                    "right": x["right"],
                    "x": x["scaled"],
                    "y": y["scaled"] * sign,
                    "x_n": x["left_n"],
                    "x_n0": x["right_n"],
                    "y_n": y["left_n"],
                    "y_n0": y["right_n"],
                    "daily_points": y["change"] * sign,
                    "lower": y["lower"] if sign > 0 else -float(y["upper"]),
                    "upper": y["upper"] if sign > 0 else -float(y["lower"]),
                }
            )
    return alt


def load_draw(src, num, m):
    path = src / f"net-{num}" / "3000.npz"
    seed = int(m.seed)
    fit.reproduce(path, seed, m.params_sha256, m.draw_sha256)
    net = fit.a.model(seed, "v17")
    with np.load(path, allow_pickle=False) as data:
        for name, block in (("G", net.G), ("prior", net.prior)):
            block.load_state_dict(
                {
                    k: (
                        torch.from_numpy(data[name + "." + k])
                        if torch.is_tensor(v)
                        else json.loads(str(data[name + "." + k]))
                    )
                    for k, v in block.state_dict().items()
                },
                strict=True,
            )
    g = fit.a.draw(net, seed)
    if fit.a.digest(g.tobytes()) != m.draw_sha256:
        raise ValueError("Replay differs")
    return g


def sensitivities(src, data):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    _, runs, _ = fit.locked()
    train, anchor, mirrored, _, sd, _ = fit.training("all")
    if "bexarotene" in set(train.drug) or ACC not in set(anchor.trial):
        raise ValueError("Require full scope")
    q = pd.DataFrame(data)[["trial", "x"]]
    q["drug"] = q.trial.map({ACC: "ACC-001", BEX: "bexarotene"})
    q["key"] = q.drug
    q = q[fit.KEYS]
    forecasts = []
    for seed in fit.SEEDS:
        n = fit.tasks().index(("all", "smooth", seed))
        m = runs[
            (runs.scope == "all")
            & (runs.method == "smooth")
            & (runs.seed == seed)
            & (runs.step == 3000)
        ]
        [row] = list(m.itertuples())
        forecasts.append(fit.predict(q, load_draw(src, n, row), sd).pred)
    vals = pd.DataFrame(data)
    vals["forecast"] = np.mean(np.array(forecasts), axis=0)
    u = fit.a.simple(mirrored, q)
    v = fit.a.simple(mirrored, q.assign(x=-q.x))
    vals["local"] = (u.local - v.local) / 2
    vals["identity"] = q.x
    return vals


def ablation(alt):
    work = fit.read(OUT / "graded.csv")
    results = []

    def add(label, base):
        scores = ["smooth_3000", "local", "zero", "identity"]
        errors = (
            base[scores].subtract(base.y, axis=0).abs().groupby(base.key).mean().mean()
        )
        results.append(
            dict(
                selection=label,
                trials=len(base),
                groups=base.key.nunique(),
                **errors.to_dict(),
            )
        )

    add("locked", work)
    add("neither small outlier", work[~work.trial.isin([CARE, ACC])])
    add("at least 20 per arm", work[work.min_n >= 20])
    add("at least 50 per arm", work[work.min_n >= 50])
    add("at least 100 per arm", work[work.min_n >= 100])
    add("without BI and crossover", work[~work.trial.isin([BI, L])])
    add("without TEAM-AD", work[work.trial != E])
    for v in alt.itertuples():
        new = pd.DataFrame(
            [
                {
                    "trial": v.trial,
                    "y": v.y,
                    "key": "ACC-001" if v.trial == ACC else "bexarotene",
                    "smooth_3000": v.forecast,
                    "local": v.local,
                    "zero": 0,
                    "identity": v.x,
                }
            ]
        )
        add(
            v.condition,
            pd.concat([work[work.trial != v.trial], new], ignore_index=True),
        )
    return pd.DataFrame(results)


def run(folder, cache, check):
    fit.locked()
    if folder:
        save(OUT / "ambar.csv", ambar(folder), check)
        save(OUT / "other_visits.csv", query(folder), check)
    if cache:
        alt = sensitivities(
            cache, fit.read(OUT / "other_visits.csv").to_dict("records")
        )
        fit.publish(OUT / "other_predictions.csv", alt, check)
    if (not folder or not cache) and not check:
        raise ValueError("Need registry and model cache")
    save(OUT / "arm_events.csv", safety(), check)
    alt = fit.read(OUT / "other_predictions.csv")
    fit.publish(OUT / "influence.csv", ablation(alt), check)
    files = [
        "outside_impact.py",
        *[
            "outside/" + p
            for p in (
                "evaluation.json",
                "events.csv",
                "flow.csv",
                "ambar.csv",
                "arm_events.csv",
                "other_visits.csv",
                "other_predictions.csv",
                "influence.csv",
            )
        ],
    ]
    fit.publish(
        OUT / "impact.json", {p: fit.stamp(OUT.parent / p) for p in files}, check
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path, nargs="?")
    cli.add_argument("cache", type=Path, nargs="?")
    cli.add_argument("--check", action="store_true")
    run(**vars(cli.parse_args()))
