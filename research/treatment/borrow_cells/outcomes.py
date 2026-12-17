"""Join the original measurements, technical repeats and blood plans after locking."""

import numpy as np
import pandas as pd

from study import (
    ALL,
    BLOOD,
    CONFIG,
    HERE,
    HI,
    LOW,
    OLD,
    PAIR,
    ROOT,
    pools,
    read,
    roster,
)


def targets():
    t = roster()
    t = t[t.fold.lt(0)].set_index("key")[["name", "family"]]
    x = read(OLD / "assays.csv")
    x = x[x.role.eq("listed")].set_index("key")
    if (
        not t.index.equals(x.index)
        or not np.allclose(x.threshold, CONFIG["cutoff"], atol=1e-13, rtol=0)
        or not x.target_call.isin(["pass", "fail"]).all()
    ):
        raise ValueError("Primary assay drift")
    v = x.target > CONFIG["cutoff"]
    if x.target.isna().any() or not x.target_call.eq("pass").equals(v):
        raise ValueError("Primary label")
    t["target"] = x.target
    t["signal"] = v.astype(int)
    t["growth_10"] = x.growth_10
    e = read(ROOT / "shared_tests/eligible.csv").set_index("key")
    t["free_min_uM"] = e.free_min_uM
    t["free_max_uM"] = e.free_max_uM
    t["fits_10"] = t.free_min_uM.ge(10).astype(float).where(t.free_min_uM.notna())
    t["above_10"] = t.free_max_uM.lt(10).astype(float).where(t.free_max_uM.notna())
    a = read(ROOT / "shared_tests/tests.csv")
    b = read(ROOT / "shared_tests/measurements.csv").set_index(["key", "level_uM"])
    if not b.index.is_unique:
        raise ValueError("Duplicated levels")
    events = {
        ALL: t[["signal", "target"]].rename(
            columns={"signal": "hit", "target": "score"}
        )
    }
    name = {HI: "high", PAIR: "pair", LOW: "low", BLOOD: "blood"}
    for scope, k in name.items():
        g = a[a.scope.eq(scope if scope != LOW else PAIR)].set_index("key")
        rows = []
        for key, s in g.iterrows():
            use = (
                [s.higher_uM]
                if scope == HI
                else [s.lower_uM]
                if scope == LOW
                else [s.higher_uM, s.lower_uM]
            )
            w = b.loc[[(key, d) for d in use]]
            if (
                len(w) != len(use)
                or w.plates.min() < 2
                or w[["first", "others", "cut", "repeat"]].isna().any().any()
            ):
                raise ValueError("Missing repeat")
            score = float(w[["first", "others"]].to_numpy().min())
            if w.cut.nunique() != 1:
                raise ValueError("Different thresholds")
            flag = int(score > w.cut.iloc[0])
            if flag != w["repeat"].min() or (scope != LOW and flag != s["pass"]):
                raise ValueError("Changed repeat rule")
            rows.append(
                {
                    "key": key,
                    "hit": flag,
                    "score": score,
                    "growth": s.growth_low if scope == LOW else s.growth,
                    "dose": use[0],
                }
            )
        f = pd.DataFrame(rows).set_index("key")
        if set(f.index) != pools()[scope] or not f.index.is_unique:
            raise ValueError("Missing outcomes")
        events[scope] = f
        t[k + "_repeat"] = f.hit
        t[k + "_score"] = f.score
        t[k + "_growth"] = f.growth
        t[k + "_uM"] = f.dose
        if scope == HI:
            t["prior_decision"] = g.prior_decision
        if scope == BLOOD:
            t["blood_low_uM"] = g.lower_uM
    j = events[PAIR]
    if not np.array_equal(
        j.hit.to_numpy(), t.loc[j.index, ["high_repeat", "low_repeat"]].min(axis=1)
    ):
        raise ValueError("Wrong independent pair")
    t = t.join(
        read(HERE / "profiles.csv").set_index("key")[
            ["ids", "used", "fewest", "most", "direct", "separate"]
        ],
        validate="1:1",
    )
    return t, events
