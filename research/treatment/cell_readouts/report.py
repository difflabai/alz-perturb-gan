"""Describe measurements at all interesting levels, including failed checks."""

import argparse
import json

import numpy as np
import pandas as pd

from compare import MMP, PRIMARY
from panels import HERE, STUDY, dump, read


def report(t):
    p = t[t.panel.eq(PRIMARY)].copy()
    p = p[p.flag | p.positive] if STUDY != "alz" else p[p.flag | p.second.le(-30)]
    p["within_lower"] = p.maximum.le(p.floor)
    p["within_upper"] = p.maximum.le(p.ceiling)
    p["first_test"] = {
        "copd": "IL-1α (% of control)",
        "osteo": "VDR (points)",
        "alz": "AChE color (points)",
    }[STUDY]
    p["other_test"] = {
        "copd": "MMP-1 (% of control)",
        "osteo": "ATP (points)",
        "alz": "AChE fluorescence (points)",
    }[STUDY]
    p["other_checks"] = {
        "copd": "total protein and IL-8 (% of control)",
        "osteo": "gain channel then antagonist and its ATP (points)",
        "alz": "with then without liver microsomes (points)",
    }[STUDY]
    p["same_sample_twice"] = p.key.isin(
        read("samples.csv.gz")
        .query('panel==@PRIMARY and scope=="all" and positive==True')
        .key
    )
    cols = [
        "name",
        "key",
        "spid",
        "level",
        "first_test",
        "first",
        "companion",
        "other_test",
        "second",
        "other_checks",
        "third",
        "fourth",
        "fifth",
        "extra_level",
        "additional_level",
        "flag",
        "positive",
        "support",
        "same_sample_twice",
        "within_lower",
        "within_upper",
        "floor",
        "ceiling",
        "repeats",
        "raw",
        "qc",
        "base_qc",
        "match",
    ]
    return p[cols].reset_index(drop=True)


def chart(t, s):
    f = t[t.panel.eq(PRIMARY)]
    m = t[t.panel.eq(MMP)]
    a = (
        f.groupby("key").flag.any().sum()
        if STUDY != "alz"
        else report(f).query("same_sample_twice==True").key.nunique()
    )
    if set(f.key) != set(read("medicines.csv").query("local_all_pair==1").key):
        raise ValueError("local completeness")
    if set(m.key) != set(read("medicines.csv").query("shared_all_pair==1").key):
        raise ValueError("short test")
    counts = [f.key.nunique(), int(a), f[f.support].key.nunique()]
    if counts != s["counts"][:3]:
        raise ValueError("article counts")
    return pd.DataFrame(
        {
            "study": s["label"],
            "stage": ["Medicines we could check", s["first"], s["second"]],
            "drugs": counts,
        }
    )


def summary():
    s = read("counts.csv")
    s = s[s.version.eq("full") & s.panel.isin([PRIMARY, MMP])]
    cols = [
        "panel",
        "scope",
        "medicines",
        "pairs",
        "open_pairs",
        "pairs_positive",
        "pairs_support",
        "pairs_continuous",
        "adjacent_twice",
        "top_neighbours",
        "disagree",
    ]
    return s[cols].reset_index(drop=True)


def audit(t):
    reg = read("rankings.csv")
    g = reg[
        reg.panel.eq(MMP) & reg.scope.eq("all") & reg["mode"].eq("matched")
    ].set_index("method")
    for d in ("", " repeat"):
        if g.loc["ParticleGAN" + d, "both"] != g.loc["Measured substitute" + d, "both"]:
            raise ValueError("edit paragraph about rankings")
    if not t[t.panel.eq(PRIMARY)].verified.all():
        raise ValueError("unconfirmed")
    x = t[t.panel.eq(MMP)]
    if not x.exact_level.all() or x.raw.any():
        raise ValueError("link status")
    r = read("levels.csv.gz")
    if (
        r.duplicated(["spid", "key", "aeid", "level"]).any()
        or not (r.high.ge(r.value) & r.low.le(r.value)).all()
    ):
        raise ValueError("median")
    if not r.wells.eq(r.ids.str.count(r"\|") + 1).all():
        raise ValueError("repeats")
    if not np.isfinite(t[["level", "companion", "first", "second"]]).all().all():
        raise ValueError("missing values")


def run(check):
    t = read("observations.csv.gz")
    audit(t)
    dump("follow.csv", report(t), check)
    dump("figure.csv", chart(t, json.loads((HERE / "story.json").read_text())), check)
    dump("overview.csv", summary(), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
