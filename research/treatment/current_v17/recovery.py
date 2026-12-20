"""Audit the original randomized pairs. No fitting or substitution of trial labels."""

import argparse
import hashlib
import json
import math
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import norm, t

HERE = Path(__file__).resolve().parent
ARCHIVE = HERE / "everyday"
P = HERE / "recovery"
D = json.loads((HERE.parent / "repurpose/freeze.json").read_text())["study"]
K = {"osteo": 2, "alz": 4, "copd": 4}[D]
N = {"osteo": 13, "alz": 78, "copd": 81}[D]
LOCKS = {
    "copd": {
        "treatment/current_v17/everyday/lock.json": "5017735a1cbbc6d8efd2ecc72ada45c83c036dcf051515ebc8d925c6cc2cafcb",
        "treatment/current_v17/everyday/results.csv": "3ee45de80d1c2ae20edd201b5c5796791c39d547f9facd609e5424359a9dad1c",
        "treatment/current_v17/everyday/comparison.csv": "282946f8a911d91c90c72539f1ee3a3fa91023f36796bef222af30ac77ce81fb",
        "treatment/current_v17/everyday/paired.csv": "ba474571c5cff985cdad1c1c8212867fdd8c662f5b0053b34c79022ac7e18e29",
        "treatment/current_v17/everyday/reports.csv": "70dba7409714927fdda2402ec1a7ec7ec91e9cedd11c235b746e78a0bf355a96",
        "treatment/current_v17/everyday/targets.csv": "9540dae3aa4d7cb85270fe295765c572cb0d7e0a60878b8658ef00d81f0626b4",
        "treatment/current_v17/everyday/harms.csv": "98c8fd65e9c69f2b949ef1f50e3eb9580ba29a18456137b466e3c7ecb51bd371",
        "treatment/current_v17/everyday/population.csv": "62e12afffffbcf610706ce958415ce0db1d180b63dd72419d7cf6b44240e0646",
        "treatment/current_v17/everyday/dependence.csv": "5cf648876c3774617ddd21d4bff6da3b4d121380ec9036ee46a2880d533cd7b5",
        "treatment/current_v17/everyday/protocols.csv": "85addc0c14bcc108a4180a4d60880cb6fbfe1b3be76cf52c4d295a365ee5f264",
        "treatment/current_v17/everyday_choices.csv": "85a2b5996cc4116ca0f408988f55b04e99d5ddfb8a32354f633019a76a22421c",
        "treatment/current_v17/RECOVERY_PLAN.md": "34b6cb162e70db11ecc7ba8ba544328ddcf307d474936683f161e30fe362d853",
    },
    "alz": {
        "treatment/current_v17/everyday/lock.json": "5ea2b22c6dfc354eda1b1190c2fa558a03602a8b4552075b1bd0600eadd069e0",
        "treatment/current_v17/everyday/results.csv": "7e4ba402a829e2f98ddeead219ebaa96eb06cb5bd6fbb7eddb1fe39c45b3900a",
        "treatment/current_v17/everyday/comparison.csv": "235a071f3784de0f19a79b3297d7467a222574753c10e64a44eb0d55a6434e7a",
        "treatment/current_v17/everyday/paired.csv": "ecaea7dc358cbc752e6161e9e053b8bc74010a3a74ac5b8fd5e2065f4baf31b9",
        "treatment/current_v17/everyday/reports.csv": "4c25307160be96288b5621314f61402652a27372d4fb27288c23f5421519c672",
        "treatment/current_v17/everyday/targets.csv": "b0566b23081ba1a3e34fa9c11dae4400d5f1c3e015888bd9fc7b7e68cacdfd09",
        "treatment/current_v17/everyday/harms.csv": "c08d75187db9d8ea2798f95ab42ea6cdf31479a937d51ef39f1204404c2339f5",
        "treatment/current_v17/everyday/population.csv": "13ce69e5b9e189e7e72c855a1095652ed3f296a1a6b92f5c4a09a6ef83c93f1f",
        "treatment/current_v17/everyday/dependence.csv": "a398c020c9f1b90a00a512d3c1470da6816f1795c013e9388fd79ae84c0eab4d",
        "treatment/current_v17/everyday/protocols.csv": "d59ca4f249e5ae7c74937662fe13b228c6b8eb528cd0f92c8f4b81ea746df291",
        "treatment/current_v17/everyday_choices.csv": "888ff32e5bf1e43b7d51699d885fd57066f608c682d59a13ff7d285bf0c035f3",
        "treatment/current_v17/RECOVERY_PLAN.md": "34b6cb162e70db11ecc7ba8ba544328ddcf307d474936683f161e30fe362d853",
    },
    "osteo": {
        "treatment/current_v17/everyday/lock.json": "d3807a5e4be279375780e3028c2bdab9e11d48873b235fe7840aa1ca84103a95",
        "treatment/current_v17/everyday/results.csv": "605b6aa6179a6d33b743a8f51dd38f7050403efdde0a9cb4225e078ffbffd0ca",
        "treatment/current_v17/everyday/comparison.csv": "1aa93102f87c9cf6d55c74aa823175ec4ef48b05a6806c3051d2ea313e2a9af5",
        "treatment/current_v17/everyday/paired.csv": "1b0dcf92c31dda555be8e4d076eb74a8425e3b6c9174cdd454b1114c6bff5b4e",
        "treatment/current_v17/everyday/reports.csv": "80c28226c36026171edc28d762915d20fef0748080583a52645c49880d76b133",
        "treatment/current_v17/everyday/targets.csv": "28fdcb2dcbab373789e9a6d2be4d897a3357c9f09de36c87a1096a684cd6130f",
        "treatment/current_v17/everyday/harms.csv": "29d75dc85a89c4def6665f31fb43ce0f77d8d40fd064bbb5683f2a045232e2e2",
        "treatment/current_v17/everyday/population.csv": "f1557abf1b6ba47d517884473e055fd2c5af6fda42097038b362e6d663235153",
        "treatment/current_v17/everyday/dependence.csv": "670d82d422ba620b06715fe8f1f67b6eb3d157d9a394a2a4b8eddfc996a99a2f",
        "treatment/current_v17/everyday/protocols.csv": "33755de6fdb64f83d046b7205e83a37f0fd69de6f4db2ab0272351f64749a6ca",
        "treatment/current_v17/everyday_choices.csv": "0772e9d9938d517b0aaa90e5aa5e211bec3df1176b9998eb081b3ec0a8ad6f42",
        "treatment/current_v17/RECOVERY_PLAN.md": "34b6cb162e70db11ecc7ba8ba544328ddcf307d474936683f161e30fe362d853",
    },
}
Z = norm.ppf(0.975)
HIGH = {"ADL", "respond_n", "respond_pct"}
LIMIT = {
    "ADL": 0.2,
    "loss": 0.2,
    "FAQ": 0.2,
    "points": 4,
    "people": 1,
    "person_year": 1,
    "risk": 1,
    "respond_n": 5,
    "respond_pct": 5,
}
NAN = float("nan")


def read(p, **kw):
    return pd.read_csv(
        p, keep_default_na=False, na_values=[""], float_precision="round_trip", **kw
    )


def save(p, x, check):
    if isinstance(x, pd.DataFrame):
        raw = x.to_csv(index=False, float_format="%.17g", lineterminator="\n").encode()
    else:
        raw = (json.dumps(x, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    if check:
        if raw != p.read_bytes():
            raise ValueError("Changed " + str(p))
    else:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(raw)


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def frozen():
    f = ARCHIVE / "lock.json"
    inputs = {**json.loads(f.read_bytes()), **LOCKS[D]}
    for s, v in inputs.items():
        if digest(HERE.parents[1] / s) != v:
            raise ValueError("Study input changed " + s)
    return read(ARCHIVE / "results.csv")


def arm_half(x):
    center, lo, hi = map(Decimal, [x.center, x.low, x.high])
    tol = max(
        Decimal(1).scaleb(min(-1, y.as_tuple().exponent)) for y in (center, lo, hi)
    )
    if not lo < center < hi or abs(hi + lo - 2 * center) > 2 * tol:
        return NAN
    return float(max(center - lo, hi - center))


def normal_errors(a, b):
    if not np.isfinite([a, b]).all() or min(a, b) <= 0:
        raise ValueError("Bad standard errors")
    return Z * np.array([abs(a - b), math.hypot(a, b), a + b])


def crude(r):
    na, nb = r.interval_n_active, r.interval_n_control
    if (
        not np.isfinite([na, nb]).all()
        or min(na, nb) <= 1
        or na > r.active_n
        or nb > r.control_n
        or not float(na).is_integer()
        or not float(nb).is_integer()
    ):
        raise ValueError("Not a verified pair of denominators")
    if not np.isfinite([r.active_n, r.control_n]).all():
        raise ValueError("Missing table totals")
    if r.sample == "table":
        if na != r.active_n or nb != r.control_n:
            raise ValueError("Counts differ")
    elif pd.notna(r.sample) and list(map(int, r.sample.split("/"))) != [na, nb]:
        raise ValueError("Changed participant counts")
    if pd.notna(r.arm_counts):
        if r.unit != "person_year" or r.interval != "Newcombe from paper":
            raise ValueError("Not an absolute risk")
        a, n, b, m = map(int, r.arm_counts.split("/"))
        if (n, m) != (na, nb):
            raise ValueError("Different populations")
    else:
        a, b = r.active_value, r.control_value
    if r.interval == "Welch":
        if (
            r.statistic != "MEAN"
            or r.uncertainty != "Standard Deviation"
            or r.unit not in {"ADL", "points", "FAQ"}
        ):
            raise ValueError("Need unadjusted mean and SD")
        if (
            not np.isfinite([r.active_spread, r.control_spread]).all()
            or min(r.active_spread, r.control_spread) < 0
            or r.active_spread + r.control_spread == 0
        ):
            raise ValueError("Invalid standard deviation")
        x, y = r.active_spread**2 / na, r.control_spread**2 / nb
        df = (x + y) ** 2 / (x**2 / (na - 1) + y**2 / (nb - 1))
        d = a - b
        margin = t.ppf(0.975, df) * math.sqrt(x + y)
        low, high = d - margin, d + margin
    else:
        if r.unit not in {
            "person_year",
            "people",
            "respond_n",
        } or not r.interval.startswith("Newcombe"):
            raise ValueError("Expected counts of people")

        def limits(x, n):
            if not (0 <= x <= n and float(x).is_integer()):
                raise ValueError("Count outside population")
            c = (x + Z**2 / 2) / (n + Z**2)
            w = Z * math.sqrt(x * (1 - x / n) + Z**2 / 4) / (n + Z**2)
            return c - w, c + w

        l, u = limits(a, na)
        h, k = limits(b, nb)
        p, q = a / na, b / nb
        d = 100 * (p - q)
        low = d - 100 * math.hypot(p - l, k - q)
        high = d + 100 * math.hypot(u - p, q - h)
    if not np.allclose([low, high], [r.crude_lower, r.crude_upper], atol=1e-10, rtol=0):
        raise ValueError("Prior calculation drift")
    return d, low, high


def interval(r, limits):
    if pd.notna(r.interval):
        if not np.isfinite(r.active_minus_control) or not np.isfinite(r.arm_difference):
            raise ValueError("Unclear contrast")
        d, low, high = crude(r)
        return r.interval, d, low, high, NAN, NAN, NAN, ""

    def omit(why):
        return "", NAN, NAN, NAN, NAN, NAN, NAN, why

    if not np.isfinite(r.active_minus_control) or not np.isfinite(r.arm_difference):
        return omit("Unmatched groups, time, outcome or direction")
    if r.trial == "NCT03345407":
        return omit("Posterior interval")
    if r.trial == "NCT04072887":
        return omit("Discontinued group and uncertain error scale")
    if r.trial in {"NCT00528996", "NCT02261727", "NCT03034967"}:
        return omit("Uncertain dispersion label")
    if r.unit in {
        "risk",
        "people",
        "person_year",
        "events",
        "respond_n",
        "respond_pct",
    }:
        return omit("No verified count pair for this definition")
    if r.statistic not in {"MEAN", "LEAST_SQUARES_MEAN"}:
        return omit("Not a mean")
    if r.unit not in {"ADL", "FAQ", "loss", "points"}:
        return omit("Different outcome type")
    if r.uncertainty == "Standard Error":
        a, b = r.active_spread, r.control_spread
        method = "Arm SE"
    elif r.uncertainty == "95% Confidence Interval":
        a, b = [arm_half(limits[r.trial, i]) / Z for i in ["active", "control"]]
        if not np.isfinite([a, b]).all():
            return omit("Asymmetric intervals")
        method = "Arm CI"
    else:
        return omit("No verified visit SD and sample sizes for unadjusted means")
    small, mid, large = normal_errors(a, b)
    d = r.arm_difference
    return method, d, d - large, d + large, d - mid, d + mid, small, ""


def classify(low, high):
    if not np.isfinite([low, high]).all():
        return "unknown"
    if low > high:
        raise ValueError("Inverted limits")
    return "favorable" if low > 0 else "unfavorable" if high < 0 else "spans zero"


def compute(r, limits):
    method, d, low, high, midlo, midhi, minimum, reason = interval(r, limits)
    if r.unit not in (set(LIMIT) | {"unclear", "median", "events"}):
        raise ValueError("Unknown scale")
    sign = 1 if r.unit in HIGH else -1
    if sign == -1:
        low, high, midlo, midhi = -high, -low, -midhi, -midlo
    floor = LIMIT.get(r.unit, NAN)
    if r.unit in {"ADL", "FAQ", "loss"}:
        floor *= r.pooled_baseline_sd
    if r.unit == "person_year" and pd.isna(r.arm_counts):
        floor = NAN
    if np.isfinite(floor) and floor <= 0:
        raise ValueError("Invalid threshold")
    effect = sign * d
    reported = r.outcome != "unknown"
    test = classify(low, high)
    size = (
        "unknown"
        if not np.isfinite([floor, high, low]).all()
        else ("below" if high < floor else "above" if low >= floor else "overlaps")
    )
    if np.isfinite(effect) and not low <= effect <= high:
        raise ValueError("Inconsistent effect")
    favorable = test == "favorable"
    aligned = bool(test != "unknown" and reported)
    same = bool((r.outcome == "pass") == favorable) if aligned else None
    sign_check = (
        np.sign(r.benefit) == np.sign(effect)
        if np.isfinite([r.benefit, effect]).all()
        else np.sign(r.active_minus_control * sign) == np.sign(effect)
        if np.isfinite([r.active_minus_control, effect]).all()
        else None
    )
    same_threshold = (
        bool((effect >= floor) == (r.larger == "yes"))
        if np.isfinite([floor, effect]).all() and r.larger in ("yes", "no")
        else None
    )
    units = (
        "people per 100"
        if r.unit in {"person_year", "people", "respond_n"}
        and method.startswith("Newcombe")
        else r.units
        if method
        else ""
    )
    return {
        "trial": r.trial,
        "drug": r.drug,
        "parent": r.parent,
        "selected": r.selected,
        "unit": r.unit,
        "statistic": r.statistic,
        "interval_unit": units,
        "status": r.outcome,
        "larger": r.larger,
        "interval": method,
        "excluded": reason,
        "effect": effect,
        "low": low,
        "high": high,
        "independent_low": midlo,
        "independent_high": midhi,
        "min_half_width": minimum,
        "reading": test,
        "independent": classify(midlo, midhi),
        "threshold": floor,
        "range_vs_threshold": size,
        "check": aligned,
        "agrees": same,
        "same_sign": sign_check,
        "same_threshold": same_threshold,
        "source": r.registry,
        "report": r.report,
    }


AUDIT = {
    "copd": {
        "recovery/arm_limits.csv": "231c0cf6b23c0807596dc22fef94826e01bb2d3d33b3865763d31a99fdf8b4e5",
        "recovery/links.csv": "b1917e5c6947b4771547b1331d5e30933c4f343878620f4c9b238262dcdb2e3d",
        "recovery_notes.csv": "1c38ac1f95ba7e78dccd33121282f90eb07d56e81c55c51593b2e951288a3229",
        "RECOVERY_PLAN.md": "34b6cb162e70db11ecc7ba8ba544328ddcf307d474936683f161e30fe362d853",
    },
    "alz": {
        "recovery/arm_limits.csv": "334caa1673fa00988eaf1680785ea8df187a1f2a2bc46c45bb550a7940a759ad",
        "recovery/links.csv": "a0535fd34f7176944f071af9b9c7896354cbf5ffffc97e09454dcf62321de976",
        "recovery_notes.csv": "8b531eb4303e61fa1421b85dfdf3cbf5776204381890f3b7952fb54cfb9b0ff1",
        "RECOVERY_PLAN.md": "34b6cb162e70db11ecc7ba8ba544328ddcf307d474936683f161e30fe362d853",
    },
    "osteo": {
        "recovery/arm_limits.csv": "fee56832761f733714410487ec1cfb25d84bd70d1dd0e8af73931bc61711dd41",
        "recovery/links.csv": "12016489163caab0140bdbbaeb3ede2186ce66bc7b85067963d4bf2417cab32d",
        "recovery_notes.csv": "e3610e5e8b16eae803685bd51582a8d80936d49ee61acfb909d7ac6f4d6332dd",
        "RECOVERY_PLAN.md": "34b6cb162e70db11ecc7ba8ba544328ddcf307d474936683f161e30fe362d853",
    },
}


def analyze():
    for path, expected in AUDIT[D].items():
        if digest(HERE / path) != expected:
            raise ValueError("Recovery source changed " + path)
    t = frozen()
    if (
        len(t) != N
        or not t.trial.is_unique
        or not t.outcome.isin(["pass", "fail", "unknown"]).all()
    ):
        raise ValueError("Trial list changed")
    q = read(HERE / "everyday_choices.csv")
    t = t.merge(
        q[["trial", "sample", "arm_counts"]], on="trial", validate="1:1", how="left"
    )
    a = read(P / "arm_limits.csv", dtype=str)
    if a.duplicated(["trial", "arm"]).any():
        raise ValueError("Duplicated group")
    src = read(ARCHIVE / "reports.csv").set_index("trial").outcomes_sha256
    if not (src.loc[a.trial].values == a.source.values).all():
        raise ValueError("Different registry files")
    limits = {(r.trial, r.arm): r for r in a.itertuples()}
    want = {
        (r.trial, k)
        for r in t.itertuples()
        for k in ("active", "control")
        if r.uncertainty == "95% Confidence Interval"
        and pd.notna(r.active_id)
        and pd.notna(r.control_id)
    }
    if set(limits) != want:
        raise ValueError("Missing or unexpected interval pair")
    for row in t.itertuples():
        for key in ["active", "control"]:
            if (row.trial, key) in limits:
                l = limits[row.trial, key]
                if (
                    l.group != getattr(row, key + "_id")
                    or float(l.center) != getattr(row, key + "_value")
                    or row.statistic != l.statistic
                ):
                    raise ValueError("Mismatched group")
    return pd.DataFrame([compute(r, limits) for r in t.itertuples()])


def run(check):
    a = analyze()
    c = a.groupby(
        ["status", "interval", "reading", "range_vs_threshold"],
        dropna=False,
        as_index=False,
    ).agg(trials=("trial", "size"), largest=("selected", "sum"))
    for name, v in [("intervals.csv", a), ("coverage.csv", c)]:
        save(P / name, v, check)
    print(
        D,
        len(a),
        int(a.interval.ne("").sum()),
        int((a.interval.ne("") & a.status.eq("unknown")).sum()),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
