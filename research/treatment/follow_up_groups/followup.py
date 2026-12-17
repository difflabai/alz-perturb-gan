"""Identify linked encounters without equating a condition code with a flare."""

import pandas as pd

from baseline import KEY, STUDY, files

fixed, id_update, YEARS = files.fixed, files.id_update, files.YEARS


def flags(v, y):
    new = y >= 2016
    code = v["ICD10CDX" if new else "ICD9CODX"].str[:3]
    exact = code.isin(["J41", "J42", "J43", "J44"] if new else ["491", "492", "496"])
    if new:
        broad = exact | v.filter(regex=r"^CCSR[1-4]X$").eq("RSP008").any(axis=1)
    else:
        broad = exact | v.CCCODEX.eq("127")

    def happened(name):
        if y < 2021:
            x = v[name + "NUM"]
            if x.isna().any() or x.lt(0).any():
                raise ValueError((y, name, "unknown counts"))
            return x.gt(0)
        x = v[name + "COND"]
        if not x.isin([1, 2]).all():
            raise ValueError((y, name, "unknown indicator"))
        return x.eq(1)

    inpatient = happened("IP")
    er = happened("ER")
    return (
        v[KEY]
        .assign(
            lung=exact,
            admitted=exact & inpatient,
            urgent=exact & (er | inpatient),
            broad_admission=broad & inpatient,
        )
        .groupby(KEY, as_index=False)
        .max()
    )


def respiratory(cache):
    panels = []
    for y in [*YEARS, max(YEARS) + 1]:
        columns = (
            ["ICD9CODX", "CCCODEX"]
            if y < 2016
            else ["ICD10CDX", "CCSR1X", "CCSR2X", "CCSR3X"]
            + (["CCSR4X"] if y >= 2022 else [])
        )
        columns += ["IPNUM", "ERNUM"] if y < 2021 else ["IPCOND", "ERCOND"]
        raw = fixed(cache, "condition", y, KEY + columns)
        for start in [y - 1, y]:
            if start not in YEARS:
                continue
            v = raw[raw.PANEL.eq(start - 1995)].copy()
            if start == 2017:
                v = id_update(v, y)
            t = flags(v, y)
            panels.append(t.assign(period=y - start))
    allflags = pd.concat(panels, ignore_index=True)
    return [allflags[allflags.period.eq(j)].drop(columns="period") for j in [0, 1]]


def supplement(cache, people):
    columns = {
        "copd": ["IPDISY1", "ERTOTY1", "IPDISY2"],
        "osteo": ["IPDISY1", "ERTOTY1", "WLKLIM3", "STPDIF3"],
        "alz": ["ADLHLP3", "IADLHP3"],
    }[STUDY]
    extra = pd.concat([fixed(cache, "panel", y, KEY + columns) for y in YEARS])
    v = people.merge(extra, on=KEY, how="left", validate="1:1")
    if v[columns].isna().any().any():
        raise ValueError("Missing interview")
    if STUDY == "copd":
        for j, r in enumerate(respiratory(cache)):
            fields = [n for n in r if n not in KEY]
            names = {c: ("before_" if j == 0 else "after_") + c for c in fields}
            v = v.merge(r.rename(columns=names), on=KEY, how="left", validate="1:1")
            for c in names.values():
                v[c] = v[c].eq(True)
        for j in [1, 2]:
            pre = "before_" if j == 1 else "after_"
            grouped = v[pre + "admitted"]
            if not ((~grouped) | v[pre + "urgent"] & v[pre + "broad_admission"]).all():
                raise ValueError("Event mismatch")
    return v
