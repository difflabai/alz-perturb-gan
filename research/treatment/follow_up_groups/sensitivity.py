"""Post hoc diagnostics. Refit the weights and export only summary ranges."""

import numpy as np
import pandas as pd

from baseline import HERE, STUDY, args, assemble, inputs, save, verify
from effects import endpoint, exams, factors, supplement


def report(v, mode, method):
    a = v["first"].to_numpy()
    y = v.event.to_numpy()
    raw = factors(v, mode)
    w = v.weight.to_numpy()
    if method == "equal start":
        w = np.ones_like(w)
    if method == "no weighting":
        ow = np.ones_like(w)
    elif method == "survey":
        ow = w.copy()
    else:
        x = raw
        if method == "age sex year":
            x = x[[k for k in x if k.startswith(("age", "SEX_", "year_"))]]
        if method == "no year":
            x = x[[k for k in x if not k.startswith("year_")]]
        p = exams.score_fit(exams.standard(x), a, w)[1]
        ow = w * np.where(a, 1 - p, p)
    if method == "trim high weights":
        for k in [1, 0]:
            side = a == k
            ow[side] = np.minimum(ow[side], np.percentile(ow[side], 95))
    row = {"method": method, "balance": exams.balance(raw, a, w, ow).after.max()}
    for name, k in [("first", 1), ("second", 0)]:
        side = a == k
        event = side & (y > 0)
        row[name + "_pct"] = np.average(y[side], weights=ow[side])
        row[name + "_effective"] = exams.effective(ow[side])
        row[name + "_effective_events"] = exams.effective(ow[event])
        row[name + "_largest_pct"] = ow[side].max() / ow[side].sum() * 100
        row[name + "_largest_event_pct"] = ow[event].max() / ow[event].sum() * 100
    row["difference"] = row["first_pct"] - row["second_pct"]
    return row


def supported(v):
    return (
        all(
            min(m.event.eq(0).sum(), m.event.eq(100).sum()) >= 10
            for _, m in v.groupby("first")
        )
        and v["first"].nunique() == 2
    )


def run(cache, write):
    people, rx, _ = inputs(cache, True)
    users = supplement(cache, people)
    rows, samples = assemble(users, rx)
    save(rows, "groups", False)
    prev = pd.read_csv(HERE / "results.csv")
    prev = pd.concat([prev, pd.read_csv(HERE / "checks.csv")], ignore_index=True)
    methods = []
    ran = []
    for r in prev.itertuples():
        if r.decision != "comparable" or r.check not in [
            "main",
            "all_hospitals",
            "urgent",
            "assistance",
            "limb",
        ]:
            continue
        if r.kind != "group" and r.second not in (
            "ibuprofen",
            "lisinopril",
            "metoprolol",
            "naproxen",
            "zolpidem",
        ):
            continue
        x = samples[r.first, r.second][1]
        mask, y = endpoint(x, r.check)
        v = x[mask & y.notna()].copy()
        v["event"] = 100 * y[v.index].astype(float)
        if not supported(v):
            raise ValueError("Small cells")
        info = {"first": r.first, "second": r.second, "check": r.check}
        for meth in [
            "no weighting",
            "survey",
            "age sex year",
            "full",
            "equal start",
            "trim high weights",
            "no year",
        ]:
            z = report(v, r.check, meth)
            if meth == "full" and not np.isclose(
                z["difference"], r.difference, rtol=1e-6, atol=1e-7
            ):
                raise ValueError("Changed estimate")
            methods.append({**info, **z})
        for name, col in [("year", ["year"]), ("survey cluster", exams.CLUSTER)]:
            if name == "survey cluster" and not (
                STUDY == "copd"
                and r.kind == "group"
                and r.check in ("main", "all_hospitals")
                or STUDY == "alz"
                and r.second == "ibuprofen"
                and r.check == "main"
            ):
                continue
            group = v.groupby(col).ngroup()
            a = []
            for g in group.unique():
                u = v.loc[group != g]
                if not supported(u):
                    continue
                z = report(u, r.check, "full")
                if (
                    z["balance"] <= 0.15
                    and min(z["first_effective"], z["second_effective"]) >= 25
                ):
                    a.append(z["difference"])
            ran.append(
                dict(
                    **info,
                    omit=name,
                    attempts=group.nunique(),
                    usable=len(a),
                    minimum=min(a) if a else "",
                    maximum=max(a) if a else "",
                )
            )
    save(pd.DataFrame(methods), "weighting", write)
    save(pd.DataFrame(ran), "sensitivity", write)
    print(len(methods), "weight fits and", len(ran), "ranges")


if __name__ == "__main__":
    a = args()
    verify(a.cache, a.download)
    run(a.cache, a.write)
