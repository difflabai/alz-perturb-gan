"""Apply the original RNA threshold and growth test to previously excluded levels."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path[:0] = [str(ROOT / name) for name in ("coverage", "repurpose")]

# isort: off
import audit
from measurements import opposition
from review import flag, growth
# isort: on

SIGNATURES = "73c4d87c130bb6ff2ffcf771f8b8fbb924e0a3c7a777715ae3b6967e67196aa6"


def read(p):
    return pd.read_csv(
        p, float_precision="round_trip", keep_default_na=False, na_values=[""]
    )


def encode(t):
    return gzip.compress(t.to_csv(index=False, float_format="%.17g").encode(), mtime=0)


def enroll():
    for name, h in json.loads((HERE / "frozen.json").read_text()).items():
        if hashlib.sha256((HERE / name).read_bytes()).hexdigest() != h:
            raise ValueError("Changed " + name)
    return read(HERE / "enrolled.csv"), json.loads(
        (ROOT / "repurpose/freeze.json").read_text()
    )


def reduce(cache):
    a, m = enroll()
    s = read(HERE / "signatures.csv.gz")
    d = read(ROOT / "mechanisms/direction.csv")
    with np.load(cache / "all.npz") as z:
        profile = z["values"]
        if hashlib.sha256(profile.tobytes()).hexdigest() != SIGNATURES:
            raise ValueError("Wrong matrix")
        np.testing.assert_array_equal(z["genes"], d.gene)
        ix = pd.Index(z["ids"]).get_indexer(s.sig_id)
        if ix.min() < 0:
            raise ValueError("Missing signature")
        y = profile[ix].astype(float)
    axis = d.direct.to_numpy()
    single = s[["key", "sig_id", "pert_dose"]].copy()
    single["score"] = opposition(y, axis)
    single["passing"] = single.score > m["cutoff"]
    complete = single.score.notna().to_numpy()
    single["observed"] = complete.astype(int)
    keys = ["key", "pert_dose"]
    g = single.groupby(keys)
    t = g.agg(
        records=("sig_id", "size"),
        observed=("observed", "sum"),
        passing=("passing", "sum"),
        minimum=("score", "min"),
        maximum=("score", "max"),
    )
    y[~complete] = 0
    agg = pd.DataFrame(y).groupby([s.key, s.pert_dose]).mean()
    if not t.index.equals(agg.index):
        raise ValueError("Misaligned grouping")
    t["score"] = opposition(agg.to_numpy(), axis)
    t.loc[t.records != t.observed, "score"] = np.nan
    t = t.reset_index()
    if (
        hashlib.sha256((cache / "growth.csv.gz").read_bytes()).hexdigest()
        != "209e65bd0d47009771c9a29159058c862d845e61eb5ce907b6fe2a83dd98a867"
    ):
        raise ValueError("Wrong growth measurements")
    measured = read(cache / "growth.csv.gz")
    observed = growth(measured[measured.key.isin(a.key)], t, m["study"] == "copd")
    observed["outcome"] = flag(observed.score, m["cutoff"])
    for name, data in [("single", single), ("concentrations", observed)]:
        (HERE / (name + ".csv.gz")).write_bytes(encode(data))


def evidence():
    a, m = enroll()
    t = read(HERE / "concentrations.csv.gz")
    old = read(ROOT / "repurpose/concentrations.csv")
    overlap = old.merge(
        t, on=["key", "pert_dose"], validate="1:1", suffixes=("_old", "")
    )
    if len(overlap) != len(old):
        raise ValueError("Missing prior level")
    for k in ("score", "anchor", "A549", "panel", "records", "observed"):
        np.testing.assert_allclose(
            overlap[k], overlap[k + "_old"], rtol=1e-10, atol=1e-12, equal_nan=True
        )
    for k in ("outcome", "growth"):
        if not overlap[k].equals(overlap[k + "_old"]):
            raise ValueError("Prior decision " + k)
    s = read(HERE / "single.csv.gz")
    sig = read(HERE / "signatures.csv.gz")
    np.testing.assert_array_equal(s.sig_id, sig.sig_id)
    np.testing.assert_array_equal(s.key, sig.key)
    np.testing.assert_array_equal(s.pert_dose, sig.pert_dose)
    if not (t.outcome == flag(t.score, m["cutoff"])).all():
        raise ValueError("Changed threshold")
    q = t.assign(dose=t.pert_dose)
    drugs = {k: x.to_dict("records") for k, x in q.groupby("key")}
    fields = []
    missing = []
    for r in a.itertuples():
        steps = audit.windows(drugs[r.key])
        item = {
            "key": r.key,
            "name": r.name,
            "group": r.group,
            "listing": r.listing,
            "stage": r.stage,
            "old_role": r.old_role,
            "peak": r.peak,
            "levels": r.levels,
        }
        for suffix, p in [("_1", r.peak_1), ("_2", r.peak_2), ("", r.peak)]:
            if np.isfinite(p):
                _, high, low, result = audit.lookup(steps, p)
            else:
                high = low = None
                result = "no peak"
            item["result" + suffix] = result
            for label, chosen in [("high", high), ("low", low)]:
                fixed = getattr(r, label + suffix)
                if chosen is None:
                    if np.isfinite(fixed):
                        raise ValueError("Missing planned level")
                elif chosen["dose"] != fixed:
                    raise ValueError("Different concentration")
                if suffix:
                    continue
                for k in (
                    "dose",
                    "score",
                    "growth",
                    "records",
                    "passing",
                    "anchor",
                    "panel",
                    "A549",
                ):
                    item[label + "_" + k] = chosen[k] if chosen else None
        item["same_growth"] = bool(
            high
            and low
            and np.isfinite(high["anchor"])
            and high["anchor"] == low["anchor"]
        )
        item["gap"] = audit.requirement({"exposure": result, "unbound": r.peak}, steps)
        item["any_positive_pair"] = any(pass_local(z) for z in steps)
        item["any_both"] = any(z[-1] == audit.PASS for z in steps)
        item["best_known"] = max(
            [z["score"] for z in drugs[r.key] if z["dose"] <= r.peak], default=None
        )
        if result == "no peak":
            for i, (p, h, l, call) in enumerate(steps):
                if call not in (audit.PASS, audit.GAP, audit.WARN):
                    continue
                missing.append(
                    {
                        "key": r.key,
                        "name": r.name,
                        "group": r.group,
                        "min_inclusive": p,
                        "max_exclusive": steps[i + 1][0]
                        if i + 1 < len(steps)
                        else None,
                        "low": l["dose"],
                        "high_score": h["score"],
                        "low_score": l["score"],
                        "high_growth": h["growth"],
                        "low_growth": l["growth"],
                        "result": call,
                    }
                )
        fields.append(item)
    out = pd.DataFrame(fields)
    known = read(ROOT / "coverage/audit.csv")
    merged = known.merge(out, on="key", validate="1:1")
    if len(merged) != len(known) or not merged.original.eq(merged.result_1).all():
        raise ValueError("Original exposure")
    second = merged.second_result.notna()
    if not merged.loc[second, "second_result"].eq(merged.loc[second, "result_2"]).all():
        raise ValueError("Second exposure")
    totals = out.groupby(["group", "result"]).size().unstack(fill_value=0)
    summary = {
        "study": m["study"],
        "threshold": m["cutoff"],
        "compounds": len(a),
        "levels": len(t),
        "signatures": len(sig),
        "excluded": len(read(HERE / "excluded.csv.gz")),
        "replayed": len(old),
        "incomplete": int(t.score.isna().sum()),
        "groups": totals.T.to_dict(),
    }
    return {
        "results.csv": out.to_csv(index=False, float_format="%.17g").encode(),
        "windows.csv": pd.DataFrame(
            missing,
            columns=[
                "key",
                "name",
                "group",
                "min_inclusive",
                "max_exclusive",
                "low",
                "high_score",
                "low_score",
                "high_growth",
                "low_growth",
                "result",
            ],
        )
        .to_csv(index=False, float_format="%.17g")
        .encode(),
        "summary.json": (
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        ).encode(),
    }


def pass_local(step):
    return step[-1] in (audit.PASS, audit.GAP, audit.WARN)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    if args.cache:
        reduce(args.cache)
    for f, b in evidence().items():
        if args.check:
            if b != (HERE / f).read_bytes():
                raise ValueError(f)
        else:
            (HERE / f).write_bytes(b)
    print((HERE / "summary.json").read_text())
