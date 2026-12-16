"""Control distributions, scale checks and release of the fixed responses."""

import argparse

import numpy as np
import pandas as pd

import link
from archive_io import CACHE, check_lock, connect, emit, level_rows, read, register


def normalization(con):
    data = level_rows()
    tests = data.loc[data.panel.eq("common"), ["aeid", "use"]]
    con.register("tests", tests)
    ctrl = con.sql("""select l.aeid,l.spid,l.level,s.signal
            from links l join tests using(aeid) join signals_mc3 s using(m3id)
            where lower(l.spid)='dmso' or lower(l.spid) like 'tetra%'
            or lower(l.spid) like 'teraoctyl%' order by l.aeid,l.m3id""").df()
    return calibrate(tests, ctrl)


def calibrate(tests, ctrl):
    if not np.isfinite(ctrl.signal).all():
        raise ValueError("nonfinite control")
    detail = []
    for row in tests.itertuples():
        a = ctrl[ctrl.aeid == row.aeid]
        neg = a[a.spid.str.lower().eq("dmso")].signal
        pos = a[~a.spid.str.lower().eq("dmso")]
        by = (
            pos.groupby("level", as_index=False)
            .signal.agg(["size", "median"])
            .reset_index()
        )
        choice = by[by["size"] >= 20].sort_values(["median", "level"]).head(1)
        low = choice["median"].iloc[0] if len(choice) else np.nan
        good = bool(
            len(neg) >= 20
            and -10 <= neg.median() <= 10
            and len(pos) >= 20
            and low < -40
        )
        detail.append(
            {
                "aeid": row.aeid,
                "solvent": len(neg),
                "solvent_median": neg.median(),
                "solvent_p05": neg.quantile(0.05),
                "solvent_p95": neg.quantile(0.95),
                "solvent_below_20": neg.lt(-20).sum(),
                "reference": "|".join(sorted(set(pos.spid))),
                "reference_wells": len(pos),
                "reference_level": choice.level.iloc[0] if len(choice) else np.nan,
                "at_level": choice["size"].iloc[0] if len(choice) else 0,
                "reference_median": low,
                "meets_controls": good,
                "eligible": row.use,
                "keep": row.use and good,
            }
        )
    return pd.DataFrame(detail)


def conversion(scale, signal):
    if not np.isfinite(signal).all():
        raise ValueError("signal")
    if scale == "native":
        return signal
    if scale == "log10":
        return 100.0 * np.power(10.0, signal)
    if scale == "log2":
        return 100.0 * np.power(2.0, signal)
    if scale == "relative":
        return signal + 100.0
    raise ValueError("unknown units")


def extract(con, samples):
    meta = link.load(con, samples)
    m = link.screen(meta, samples)
    pd.testing.assert_frame_equal(
        link.ledger(m), read("ledger.csv.gz"), check_dtype=False, check_exact=True
    )
    pd.testing.assert_frame_equal(
        link.grid(m), read("grid.csv.gz"), check_dtype=False, check_exact=True
    )
    ok = m.loc[
        m.decision == "use",
        [
            "m3id",
            "m0id",
            "m1id",
            "m2id",
            "m4id",
            "aeid",
            "spid",
            "level",
            "apid",
            "rowi",
            "coli",
            "documented",
            "scale",
        ],
    ]
    con.register("ok", ok)
    q = con.sql("""select o.*,v.eb,v.ep,v.signal
                 from ok o join signals_mc3 v using(m3id) order by o.m3id""").df()
    if q.m3id.duplicated().any() or len(q) != len(ok):
        raise ValueError("missing responses")
    return q


def verify(con, q):
    # Validate the acquired responses against the linked MC2 and MC0 records, if available.
    register(con, "mc2", "m2id signal", observations=True)
    register(con, "mc0", "m0id signal", observations=True)
    con.register("dataframe", q)
    a = con.sql("""select q.m3id,v.signal as corrected,r.signal as measured from dataframe q
             join signals_mc2 v using(m2id) join signals_mc0 r using(m0id)
             order by m3id""").df()
    ref = q.loc[q.documented].sort_values("m3id")
    if not np.array_equal(a.m3id, ref.m3id):
        raise ValueError("raw link")
    if not np.isfinite(a.corrected).all() or not np.isfinite(a.measured).all():
        raise ValueError("missing raw signal")
    if not np.allclose(a.corrected, a.measured, rtol=1e-6, atol=1e-6):
        raise ValueError("raw/corrected")
    original = a.corrected.to_numpy()
    native = ref.scale.isin(["native", "log10"]).to_numpy()
    np.testing.assert_allclose(
        original[native], ref.signal.to_numpy()[native], rtol=1e-6, atol=1e-6
    )
    ok = ~native
    if not ref.eb[ok].gt(0).all():
        raise ValueError("invalid baseline")
    if not ref.ep[ref.scale == "relative"].eq(0).all():
        raise ValueError("positive control")
    np.testing.assert_allclose(
        100 * original[ok] / ref.eb.to_numpy()[ok],
        ref.reading.to_numpy()[ok],
        rtol=1e-5,
        atol=1e-5,
    )
    return a


def units(q):
    q = q.copy()
    q["reading"] = np.nan
    for scale, sub in q.groupby("scale"):
        q.loc[sub.index, "reading"] = conversion(scale, sub.signal.to_numpy())
    if not np.isfinite(q.reading).all():
        raise ValueError("response scale")
    if not q.loc[q.scale.isin(["relative", "log2"]), "eb"].gt(0).all():
        raise ValueError("baseline must be positive")
    return q


def summaries(q):
    # Collapse repeats only within a fixed sample and nominal concentration.
    cols = ["aeid", "level", "spid", "documented"]
    s = q.groupby(cols, as_index=False).agg(
        wells=("m3id", "size"),
        plates=("apid", "nunique"),
        first_id=("m3id", "min"),
        last_id=("m3id", "max"),
        lo=("reading", "min"),
        hi=("reading", "max"),
        reading=("reading", "median"),
    )
    s.loc[~s.documented, "plates"] = np.nan
    return s.sort_values(cols, ignore_index=True)


def run(check):
    check_lock()
    con = connect()
    con.read_parquet(str(CACHE / link.LOCK)).create_view("links")
    register(con, "mc0", "m0id acid spid apid rowi coli kind good conc")
    register(con, "mc3", "m3id eb ep signal", observations=True)
    controls = normalization(con)
    emit("controls.csv", controls, check)
    print(
        "control checks",
        len(controls),
        controls.meets_controls.sum(),
        controls.keep.sum(),
        flush=True,
    )
    print(
        controls[~controls.meets_controls][
            ["aeid", "solvent_median", "reference_median"]
        ]
    )
    q = units(extract(con, read("samples.csv.gz")))
    values = verify(con, q)
    # Keep raw observations in the replay directory. The repository includes
    # per-sample summaries, counts, first and last IDs and a raw replay hash.
    z = q.merge(values, how="left", on="m3id", validate="1:1")
    if not z.m3id.is_monotonic_increasing:
        raise ValueError("order")
    import hashlib

    h = hashlib.sha256()
    for i in range(0, len(z), 50000):
        block = (
            z.iloc[i : i + 50000]
            .to_csv(
                index=False, header=i == 0, float_format="%.17g", lineterminator="\n"
            )
            .encode()
        )
        h.update(block)
    sig = pd.DataFrame(
        [{"wells": len(q), "linked": len(values), "sha256": h.hexdigest()}]
    )
    print(sig.to_string(index=False))
    emit("raw_check.csv", sig, check)
    emit("readings.csv.gz", summaries(q), check)
    con.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    run(not ap.parse_args().write)
