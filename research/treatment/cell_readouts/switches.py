"""Keep drug identities and track which warnings are lost or gained."""

import argparse

import pandas as pd

from panels import dump, read
from time_checks import anchor, common, definitions, label, records, roster

KEY = ["key", "level"]


def labeled(f, b, version, window):
    lines, summary = common(f, version)
    x = label(b, summary)
    v = x[
        KEY
        + [
            "name",
            "available",
            "activity",
            "lines",
            "within",
            "flag20",
            "prism_level",
            "prism_median",
        ]
    ].copy()
    v.loc[~v.available, "flag20"] = float("nan")
    v["warning"] = v.flag20.eq(1) & v.available
    return v.assign(window=window, version=version), lines


def isolate(changed, short, long, version):
    u = short.merge(changed[KEY], on=KEY, validate="m:1")
    q = long.merge(changed[KEY], on=KEY, validate="m:1")
    a = u.merge(
        q, on=[*KEY, "cell"], how="left", suffixes=("_old", "_long"), validate="1:1"
    )
    a = a.merge(changed[KEY + ["name"]], on=KEY, validate="m:1")
    a["shared"] = a.activity_long.notna()
    for s in ("old", "long"):
        a["shared_" + s] = (
            a["activity_" + s]
            .where(a.shared)
            .groupby([a[c] for c in KEY])
            .transform("median")
        )
    return a.assign(version=version)


def run(check):
    x = records()
    x = x[x.panel.eq("common")]
    b = anchor(
        read("../outside_growth/predictions_100.csv.gz"),
        read("../outside_growth/cohorts.csv"),
        roster(),
    )
    summaries = []
    lines = []
    checks = []
    for ver in [
        "all",
        "merged lines",
        "strict",
        "exact",
        "reviewed",
        "no named co-treatment",
    ]:
        labels = {}
        by_line = {}
        for w, ids in definitions().items():
            if not ids:
                continue
            k, l = labeled(x[x.aeid.isin(ids)], b, ver, w)
            labels[w] = k
            by_line[w] = l
            checks.append(k)
            orig = labels["Original"]
            eligible = orig.available & k.available
            summaries.append(
                {
                    "version": ver,
                    "window": w,
                    "levels": int(k.available.sum()),
                    "warnings": int(k.warning.sum()),
                    "shared": int(eligible.sum()),
                    "joint": int((orig.warning & k.warning).sum()),
                    "lost": int((orig.warning & eligible & ~k.warning).sum()),
                    "gained": int((~orig.warning & eligible & k.warning).sum()),
                    "unavailable": int((orig.warning & ~eligible).sum()),
                }
            )
            if not orig[KEY].equals(k[KEY]):
                raise ValueError("ordering")
        d = orig[
            (orig.warning | labels["Longer"].warning)
            & orig.available
            & labels["Longer"].available
        ]
        lines.append(isolate(d, by_line["Original"], by_line["Longer"], ver))
    dump("windows.csv", pd.DataFrame(summaries), check)
    a = pd.concat(checks, ignore_index=True)
    dump("positive_windows.csv", a[a.key.isin(a[a.warning].key)], check)
    dump("shared_lines.csv", pd.concat(lines, ignore_index=True), check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
