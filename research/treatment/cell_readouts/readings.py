"""Read the preselected public endpoints. Preserve normalized values and repeat counts."""

import argparse
import hashlib

import numpy as np
import pandas as pd

from panels import STUDY, assigned, dump, read, verify
from source import drugs, eligible, get, grid, register, setup


def extract(c):
    ctrl = read("controls.csv")
    f = eligible(
        drugs(c).merge(
            ctrl[["aeid", "acid", "panel", "scale", "use"]],
            on=["aeid", "acid"],
            validate="m:1",
        )
    )
    pd.testing.assert_frame_equal(
        grid(f), read("roster.csv.gz"), check_exact=True, check_dtype=False
    )
    q = f[f.decision.eq("use") & f.scale.ne("unresolved") & f.scale.ne("log2")].copy()
    for tab, spec in [
        ("mc3", "m3id eb ep signal"),
        ("mc0", "m0id signal"),
        ("mc2", "m2id signal"),
    ]:
        register(c, tab, spec, True)
    c.register("samples", q)
    w = c.sql("""select q.*,x.signal,x.eb,x.ep,v.signal as raw,y.signal as pre
 from samples q join signals_mc3 x using(m3id) left join signals_mc0 v using(m0id)
 left join signals_mc2 y using(m2id) order by m3id""").df()
    if (
        len(w) != len(q)
        or not w.m3id.is_unique
        or not w.documented.eq(w.raw.notna() & w.pre.notna()).all()
    ):
        raise ValueError("well mismatch")
    if not np.isfinite(w.signal).all():
        raise ValueError("response")
    a = w[w.documented].copy()
    np.testing.assert_allclose(a.raw, a.pre, rtol=1e-6, atol=1e-6)
    same = a.scale.isin(["log10", "points"])
    np.testing.assert_allclose(a.raw[same], a.signal[same], rtol=1e-6, atol=1e-6)
    b = a[~same]
    if not b.eb.gt(0).all() or not b.ep.eq(0).all() or not b.scale.eq("relative").all():
        raise ValueError("unexpected reference")
    np.testing.assert_allclose(100 * b.raw / b.eb, b.signal + 100, rtol=1e-5, atol=1e-5)
    w["response"] = w.signal
    u = w.scale.eq("relative")
    w.loc[u, "response"] = 100 + w.loc[u, "signal"]
    u = w.scale.eq("log10")
    w.loc[u, "response"] = 100 * 10 ** w.loc[u, "signal"]
    audit = []
    for j, z in w.groupby("aeid"):
        cols = [
            "m0id",
            "m1id",
            "m2id",
            "m3id",
            "m4id",
            "signal",
            "raw",
            "pre",
            "eb",
            "ep",
            "response",
        ]
        data = (
            z[cols]
            .to_csv(index=False, lineterminator="\n", float_format="%.17g")
            .encode()
        )
        audit.append(
            {
                "aeid": j,
                "wells": len(z),
                "raw": int(z.documented.sum()),
                "plate": int(z.apid.notna().sum()),
                "keys": z.key.nunique(),
                "samples": z.spid.nunique(),
                "levels": z.level.nunique(),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    return w, pd.DataFrame(audit)


def summarize(w):
    cols = [
        "key",
        "name",
        "spid",
        "aeid",
        "level",
        "match",
        "dtxsid",
        "qc",
        "base_qc",
        "use",
        "scale",
    ]
    x = w.groupby(cols, as_index=False, dropna=False).agg(
        wells=("response", "size"),
        plates=("apid", "nunique"),
        documented=("documented", "all"),
        low=("response", "min"),
        high=("response", "max"),
        value=("response", "median"),
        ids=("m3id", lambda z: "|".join(map(str, z))),
    )
    return x.sort_values(["key", "spid", "aeid", "level"], ignore_index=True)


def run(check):
    verify()
    c = setup()
    get(c)
    w, audit = extract(c)
    dump("raw.csv", audit, check)
    current = assigned()
    z = w[
        w.key.isin(current.key) & w.studies.str.contains(STUDY, na=False, regex=False)
    ]
    if set(z.key) != set(w[w.key.isin(current.key)].key):
        raise ValueError("roster")
    y = summarize(z)
    dump("levels.csv.gz", y, check)
    print(STUDY, len(w), len(z), len(y), y.key.nunique(), z.documented.sum())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    run(not p.parse_args().write)
