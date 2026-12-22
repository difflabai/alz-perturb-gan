"""Read the fixed treatment comparisons, preserving endpoint and denominator differences."""

import argparse
import math
from statistics import NormalDist

from iteration_scope import local_imports, require_local

with local_imports():
    import matched_evidence_fit as f
require_local(f)
D, P, s = f.D, f.P, f.s
Z = NormalDist().inv_cdf(0.975)
SOURCE = ["endpoints.csv", "safety.csv"] + (
    ["nebulizer.csv", "powder.csv"] if D == "copd" else []
)


def counts(a, n):
    if any(type(t) is not int for t in (a, n)) or not 0 <= a <= n or n < 1:
        raise ValueError("Check counts")
    return a / n


def wilson(a, n):
    p = counts(a, n)
    term = Z * math.sqrt(p * (1 - p) / n + Z**2 / (4 * n**2))
    return tuple((p + Z**2 / (2 * n) + d * term) / (1 + Z**2 / n) for d in (-1, 1))


def delta(a, n, b, m):
    p, q = counts(a, n), counts(b, m)
    x, y = wilson(a, n)
    u, v = wilson(b, m)
    return {
        "effect": 100 * (p - q),
        "low": 100 * (p - q - math.hypot(p - x, v - q)),
        "high": 100 * (p - q + math.hypot(y - p, q - u)),
    }


def bounds(a, n, b, m, N, M):
    counts(a, n)
    counts(b, m)
    if n > N or m > M:
        raise ValueError("Negative unobserved count")
    # Complete the two groups with all possible event assignments.
    return {
        "both_none": 100 * (a / N - b / M),
        "worst": 100 * (a / N - (b + M - m) / M),
        "best": 100 * ((a + N - n) / N - b / M),
    }


def read(file):
    if file not in SOURCE:
        raise ValueError("Unknown input")
    data = s.read(P / file)
    if not data or any(
        None in x or None in x.values() or not x["source"].startswith("https://")
        for x in data
    ):
        raise ValueError("Incomplete source")
    return data


def benefit(r):
    if D == "osteo":
        a, b, n, m, N, M = [
            int(r[k])
            for k in (
                "active",
                "control",
                "y_n",
                "y_m",
                "enrolled_active",
                "enrolled_control",
            )
        ]
        # More fractures under placebo mean a positive benefit.
        return dict(
            scale="fewer per 100",
            **delta(b, m, a, n),
            **bounds(b, m, a, n, M, N),
            target=math.log(b / (m - b)) - math.log(a / (n - a)),
            placebo=b / m,
            interval="Newcombe",
        )
    y = float(r["estimate"])
    how = "reported"
    if r["id"] == "Long":
        from scipy.stats import t as student

        n, m = int(r["y_n"]), int(r["y_m"])
        va, vb = 17.251**2 / n, 18.268**2 / m
        df = (va + vb) ** 2 / (va**2 / (n - 1) + vb**2 / (m - 1))
        width = float(student.ppf(0.975, df)) * math.sqrt(va + vb)
        lo, hi = y - width, y + width
        how = "Welch from arm SD"
    elif r["se"]:
        se = float(r["se"])
        how = "reported SE"
    elif r["low"] and r["high"]:
        lo, hi = float(r["low"]), float(r["high"])
    elif r["id"] == "GLOW7" and not r["low"] and not r["high"]:
        how = "unavailable"
        lo = hi = ""
    else:
        raise ValueError("Expected an interval")
    if how == "reported SE":
        if se <= 0:
            raise ValueError("Bad standard error")
        lo, hi = y - Z * se, y + Z * se
    if not math.isfinite(y) or lo != "" and not lo < y < hi:
        raise ValueError("Bad interval")
    return {
        "scale": "points",
        "effect": y,
        "low": lo,
        "high": hi,
        "interval": how,
        "target": y,
        "placebo": "",
    }


def observations():
    q = f.inputs()
    rows = read("endpoints.csv")
    if [r["id"] for r in rows] != q.id.tolist():
        raise ValueError("Outcome keys changed")
    out = []
    for r, u in zip(rows, q.itertuples(), strict=True):
        if not r["locator"] or not r["p"] or min(int(r["y_n"]), int(r["y_m"])) <= 0:
            raise ValueError("Missing record")
        if u.id != "HORIZON" and min(int(r["x_n"]), int(r["x_m"])) <= 0:
            raise ValueError("Missing input group sizes")
        out.append(
            dict(
                id=u.id,
                trial=u.trial,
                main=u.main,
                visit=u.visit,
                x=u.x,
                n=int(r["y_n"]),
                m=int(r["y_m"]),
                **benefit(r),
                p=r["p"],
            )
        )
    return out


def safety():
    out = []
    keys = set()
    for r in read("safety.csv"):
        n, m = int(r["n"]), int(r["m"])
        for kind, a, b in (
            (r["event"], r["active"], r["control"]),
            (r["total"], r["all_active"], r["all_control"]),
        ):
            if not kind:
                if a or b:
                    raise ValueError("Unlabeled outcome")
                continue
            key = r["id"], kind
            if key in keys:
                raise ValueError("Duplicate event rate")
            keys.add(key)
            if (
                a == b == ""
                and r["id"].startswith("GOLDEN3-")
                and kind.startswith("trial exit")
            ):
                rate = {"effect": "", "low": "", "high": ""}
            else:
                rate = delta(int(a), n, int(b), m)
            out.append(
                dict(
                    id=r["id"],
                    event=kind,
                    at=r["followup"],
                    active=a,
                    n=n,
                    control=b,
                    m=m,
                    **rate,
                    source=r["source"],
                )
            )
    if {k for k, _ in keys} != set(f.inputs().id):
        raise ValueError("Check safety data coverage")
    return out


def inhalers():
    powder = []
    for r in read("powder.csv"):
        v, w = map(float, (r["active_pct"], r["control_pct"]))
        if not (0 <= v <= 100 and 0 <= w <= 100):
            raise ValueError("Bad percentages")
        powder.append(dict(**r, extra=round(v - w, 1)))
    if [(r["id"], r["weeks"]) for r in powder] != [
        ("GLOW1", "26"),
        ("GLOW2", "26"),
        ("GLOW7", "26"),
        ("GLOW2", "52"),
    ]:
        raise ValueError("Visit overlap")
    nebs = []
    ctrl = {}
    sizes = {r["id"]: (int(r["y_n"]), int(r["y_m"])) for r in read("endpoints.csv")}
    for r in read("nebulizer.csv"):
        k = r["id"]
        trial = k.split("-")[0]
        a, n, b, m, N, M = [
            int(r[g])
            for g in ("active", "n", "control", "m", "itt_active", "itt_control")
        ]
        if sizes[k] != (N, M) or ctrl.setdefault(trial, (b, m, M)) != (b, m, M):
            raise ValueError("Mismatched nebulizer study")
        if not 0 < float(r["low"]) < float(r["odds"]) < float(r["high"]):
            raise ValueError("Check odds ratios")
        for scope in ("itt", "printed"):
            T, U = int(r[scope + "_active"]), int(r[scope + "_control"])
            nebs.append(
                dict(
                    id=k,
                    denominators=scope,
                    n=n,
                    m=m,
                    N=T,
                    M=U,
                    **delta(a, n, b, m),
                    **bounds(a, n, b, m, T, U),
                )
            )
    if len(nebs) != 8 or {r["id"] for r in nebs} != {
        k for k in sizes if k.startswith("GOLDEN")
    }:
        raise ValueError("Nebulizer coverage")
    return {"response": powder, "missing": nebs}


def compute(check):
    out = {"observed": observations(), "events": safety()}
    if D == "copd":
        out.update(inhalers())
    for name, rows in out.items():
        s.save(P / (name + ".csv"), rows, check)
    s.store_json(
        P / "observations.json",
        {
            key: s.digest(P / key)
            for key in ("inputs.csv", *SOURCE, *(name + ".csv" for name in out))
        },
        check,
    )
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    args = cli.parse_args()
    print({k: len(v) for k, v in compute(args.check).items()})
