"""Did the separate 2013 generic-name correction change a study input?"""

import csv

import pandas as pd

from baseline import HERE, KEY, args, files, groups, save, verify


def run(a):
    cache = a.cache
    m = next(iter(csv.DictReader((HERE / "correction.csv").read_text().splitlines())))
    files.MAPPING["generic", 2013] = m
    verify(cache, a.download)
    orig = files.fixed(
        cache, "purchases", 2013, KEY + ["RXRECIDX", "PURCHRD", "RXDRGNAM"]
    )
    new = files.fixed(cache, "generic", 2013, ["DUPERSID", "RXRECIDX", "RXDRGNAM"])
    z = orig.merge(
        new, on=["DUPERSID", "RXRECIDX"], how="outer", validate="1:1", indicator=True
    )
    if not z._merge.eq("both").all():
        raise ValueError("Lost records")
    q = z.loc[z.PANEL.eq(18) & z.PURCHRD.isin([1, 2])].copy()
    x = q.RXDRGNAM_x.str.lower().str.strip()
    y = q.RXDRGNAM_y.str.lower().str.strip()
    al = groups()
    choices = {
        w.replace("_", " ")
        for field in ["reference", "others", "extra_exclusions"]
        for v in al[field]
        for w in v.split()
    }

    def has(s):
        comp = s.str.split(r"\s*(?:-|;|/| and )\s*", regex=True).explode()
        return comp[comp.isin(choices)].index

    if len(q.index[x.ne(y)].intersection(has(x).union(has(y)))):
        raise ValueError("Group assignments may change")
    first = q[q.PURCHRD.eq(1)]
    if (
        not first.assign(v=x)
        .groupby(KEY)
        .v.nunique()
        .equals(first.assign(v=y).groupby(KEY).v.nunique())
    ):
        raise ValueError("Count changed")
    save(
        pd.DataFrame(
            [
                {
                    "records": len(z),
                    "in_rounds": len(q),
                    "different_names": x.ne(y).sum(),
                    "affected_groups": 0,
                    "changed_round_one_count": 0,
                }
            ]
        ),
        "correction_check",
        a.write,
    )


if __name__ == "__main__":
    run(args())
