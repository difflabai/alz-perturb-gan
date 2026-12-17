"""Compare observations only within a substance, sample and concentration."""

import argparse

import numpy as np
import pandas as pd

from panels import STUDY, assigned, dump, read, verify

PRIMARY = {"copd": "Bronchial", "osteo": "VDR", "alz": "AChE"}[STUDY]
MMP = "Mitochondria"
K = ["key", "spid"]
BASE = K + ["name", "qc", "base_qc", "match"]
RANGES = ["all", "floor", "ceiling", "new_min", "new_max"]
RULES = ["full", "exact", "certificate", "related", "unknown", "raw"]


def inputs():
    metadata = assigned()[
        ["key", "name", "result", "free_peak_min_uM", "free_peak_max_uM"]
    ].rename(columns={"free_peak_min_uM": "floor", "free_peak_max_uM": "ceiling"})
    notes = read("../active_parent/levels.csv")
    u = notes[notes.kind.isin(["estimated free", "measured free"])]
    second = u.groupby("key", as_index=False).agg(
        new_min=("free_min_uM", "min"), new_max=("free_max_uM", "max")
    )
    return metadata.merge(second, on="key", how="left", validate="1:1")


def endpoint(t, i):
    f = t.loc[
        t.aeid == i, [*BASE, "level", "value", "wells", "documented", "use"]
    ].copy()
    return f.rename(
        columns={
            k: k + str(i) for k in ["level", "value", "wells", "documented", "use"]
        }
    )


def align(t, i, need, near, extras):
    a = endpoint(t, i)
    x = "level" + str(i)
    a["level"] = a[x]
    if not len(a):
        return a
    for j in need + list(near) + list(extras):
        b = endpoint(t, j).drop(columns=BASE[2:])
        y = "level" + str(j)
        tol = near.get(j, extras.get(j, 1))
        if tol == 1:
            b = b.rename(columns={y: "level"})
            a = a.merge(
                b,
                on=K + ["level"],
                how="inner" if j not in extras else "left",
                validate="1:1",
            )
            a[y] = a.level.where(a["value" + str(j)].notna())
        else:
            q = a[K + ["level"]].merge(b, on=K, validate="m:m")
            q["distance"] = np.maximum(q.level / q[y], q[y] / q.level)
            q = (
                q[q.distance <= tol]
                .sort_values([*K, "level", "distance", y])
                .drop_duplicates(K + ["level"])
            )
            a = a.merge(
                q.drop(columns="distance"),
                on=K + ["level"],
                how="inner" if j not in extras else "left",
                validate="1:1",
            )
    ids = [str(j) for j in [i, *need, *near]]
    a["verified"] = a[["use" + j for j in ids]].all(axis=1)
    a["raw"] = a[["documented" + j for j in ids]].all(axis=1)
    a["repeats"] = a[["wells" + j for j in ids]].min(axis=1)
    a["maximum"] = a[["level" + j for j in ids]].max(axis=1)
    a["minimum"] = a[["level" + j for j in ids]].min(axis=1)
    a["first"] = a["value" + str(i)]
    a["second"] = a["value" + ids[1]]
    a["companion"] = a["level" + ids[1]]
    a["exact_level"] = a.minimum.eq(a.maximum)
    return a.sort_values([*K, "level"], ignore_index=True)


def views(t):
    a = align(t, 1854, [799], {}, {798: 1})
    a["panel"] = MMP
    a["third"] = a.value798
    a["flag"] = a["first"].le(-30)
    a["healthy"] = a.second.ge(-20)
    a["positive"] = a.flag & a.healthy
    a["support"] = a.positive & a.third.le(-15)
    a["conflict"] = a.flag & ~a.healthy
    yield a
    if STUDY == "copd":
        a = align(t, 188, [194, 198], {}, {2883: 1})
        a["panel"] = PRIMARY
        a["third"] = a.value198
        a["fourth"] = a.value2883
        a["flag"] = a["first"].le(70) & a.second.le(70)
        a["healthy"] = a.third.ge(80)
        a["positive"] = a.flag & a.healthy
        a["support"] = (
            a.positive & a["first"].le(0.7 * a.third) & a.second.le(0.7 * a.third)
        )
        a["conflict"] = a.flag & ~a.healthy
        yield a
    if STUDY == "osteo":
        a = align(t, 1131, [1331], {}, {1130: 1, 1132: 1.25, 1133: 1.25})
        a["panel"] = PRIMARY
        a["third"] = a.value1130
        a["fourth"] = a.value1132
        a["fifth"] = a.value1133
        a["extra_level"] = a.level1132
        a["flag"] = a["first"].ge(30)
        a["healthy"] = a.second.ge(-20)
        a["positive"] = a.flag & a.healthy
        a["support"] = a.positive & a.third.ge(15)
        a["conflict"] = (
            a.positive
            & a.fourth.le(-30)
            & a.fifth.ge(-20)
            & a.level1132.eq(a.level1133)
        )
        yield a
    if STUDY == "alz":
        a = align(t, 2210, [], {2112: 1.25}, {3189: 1.01, 3190: 1.01})
        a["panel"] = PRIMARY
        a["third"] = a.value3189
        a["fourth"] = a.value3190
        a["extra_level"] = a.level3189
        a["additional_level"] = a.level3190
        a["flag"] = a["first"].le(-30)
        a["positive"] = a.flag & a.second.le(-30)
        a["support"] = a.positive & a.third.le(-30) & a.fourth.le(-30)
        a["conflict"] = a.flag.ne(a.second.le(-30))
        # Two sample codes have nearly identical concentration series. Require
        # one-to-one links, breaking a tie by distance and then lower level.
        a["distance"] = a.maximum / a.minimum
        a = a.sort_values([*K, "distance", "level"]).drop_duplicates(K + ["companion"])
        if a.duplicated(K + ["companion"]).any():
            raise ValueError("reused fluorescence")
        yield a
        for name, i, j in [
            ("Neural precursor", 2791, 2792),
            ("Glutamate neurons", 3069, 3070),
            ("GABA neurons", 3166, 3167),
            ("LUHMES", 2701, 2703),
        ]:
            a = align(t, i, [j], {}, {})
            if not len(a):
                continue
            a["panel"] = name
            a["flag"] = a["first"].ge(120)
            a["healthy"] = a.second.ge(90)
            a["positive"] = a.flag & a.healthy
            a["support"] = a.positive & a.repeats.ge(2)
            a["conflict"] = a.flag & ~a.healthy
            yield a


def join():
    f = read("levels.csv.gz")
    columns = [
        "panel",
        *BASE,
        "level",
        "companion",
        "minimum",
        "maximum",
        "repeats",
        "raw",
        "verified",
        "exact_level",
        "first",
        "second",
        "third",
        "fourth",
        "fifth",
        "extra_level",
        "additional_level",
        "flag",
        "healthy",
        "positive",
        "support",
        "conflict",
    ]
    t = pd.concat(list(views(f)), ignore_index=True).reindex(columns=columns)
    if (
        t.duplicated(["panel", *K, "level"]).any()
        or t.positive.isna().any()
        or (t.maximum < t.minimum).any()
    ):
        raise ValueError("units")
    u = t.merge(inputs().drop(columns="name"), on="key", validate="m:1")
    if len(u) != len(t):
        raise ValueError("missing material")
    return u.sort_values(["panel", *K, "level"], ignore_index=True)


def run(check):
    verify()
    t = join()
    dump("observations.csv.gz", t, check)
    print(STUDY, t.groupby("panel").key.nunique().to_dict(), len(t))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
