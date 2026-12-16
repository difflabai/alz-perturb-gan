"""Choose the highest eligible exposure per drug before ordering the fixed top tens."""

import argparse

import pandas as pd

from archive_io import emit, read, study
from assess import BASIC, PG, RAW, SIZES, anchor
from bridge import roster


def choose(t, methods):
    pool = t.sort_values(["key", "level"]).drop_duplicates("key", keep="last").copy()
    pool[RAW[0]] = pool.level
    pool[RAW[1]] = -pool.prism_median
    rows = []
    for method in [*methods, *RAW]:
        top = pool.sort_values([method, "key"], ascending=[False, True]).head(10)
        for rank, r in enumerate(top.to_dict("records"), 1):
            rows.append(
                dict(
                    method=method,
                    rank=rank,
                    score=r[method],
                    **{k: r[k] for k in [*BASIC, "within"]},
                )
            )
    return pd.DataFrame(rows)


def run(check):
    plans = []
    for frac in SIZES:
        pred = read(f"predictions_{frac}.csv.gz")
        methods = read(f"../growth_transfer/weights_{frac}.csv").method.tolist()
        t = anchor(pred, read("cohorts.csv"), roster())
        if frac == 25:
            key = t[BASIC]
        else:
            pd.testing.assert_frame_equal(key, t[BASIC], check_exact=True)
        if PG not in methods or len(methods) != 42 or t.key.nunique() == 0:
            raise ValueError("selection")
        if frac != 100:
            continue
        for site, part in [("joint", t), (study(), t[t.local])]:
            for scope, frame in [("all", part), ("blood", part[part.within])]:
                if frame.empty:
                    continue
                picks = choose(frame, methods).assign(study=site, scope=scope)
                if (
                    picks.duplicated(["method", "key"]).any()
                    or picks.groupby("method")
                    .size()
                    .ne(min(10, frame.key.nunique()))
                    .any()
                ):
                    raise ValueError("multiple per parent")
                print(
                    site,
                    scope,
                    len(frame),
                    frame.key.nunique(),
                    "drugs",
                    len(set(picks.key)),
                    "picked",
                )
                plans.append(picks)
    emit("frozen_choices.csv.gz", pd.concat(plans, ignore_index=True), check)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    run(not ap.parse_args().write)
