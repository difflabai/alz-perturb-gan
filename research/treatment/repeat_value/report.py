"""One fixed plate order for the explorer and the ten-place budget chart."""

import argparse

from evaluate import COMMON, DIRECT, HIGH, TEN
from roster import STUDY, dump, read
from vary import ALL


def tables(check):
    p = read("fixed.csv.gz")
    q = p[p.roster.eq(COMMON) & p.panel.eq(HIGH) & p.cross.eq(0)].copy()
    z = read("selections.csv.gz")
    ten = z[
        z.roster.eq(COMMON)
        & z.panel.eq(HIGH)
        & z.cross.eq(0)
        & z.method.eq(DIRECT)
        & z.policy.eq(TEN)
    ]
    q["top_ten"] = q.key.isin(ten.key).astype(int)
    q["repeated"] = q.hit * q.second_hit
    if q.top_ten.sum() != 10 or q.repeated.gt(q.top_ten).any():
        raise ValueError("unexpected fixed ten")
    cols = [
        "key",
        "name",
        "family",
        "pert_dose",
        "rna_plate",
        "direct",
        "hit",
        "second_rna_plate",
        "second_direct",
        "second_hit",
        "top_ten",
        "repeated",
        "growth",
        "free_peak_min_uM",
    ]
    dump("medicines.csv", q[cols].sort_values("name"), check)
    data = read("shuffles.csv")
    part = data[data.method.isin([ALL, DIRECT])].copy()
    part["orders_lost"] = (part.orders * part.any_loss).round().astype(int)
    part["percent_kept"] = (100 * part.retained).round(1)
    part["label"] = part.policy.map(
        {
            ALL: "Repeat every positive",
            "Up to ten": "Keep up to ten",
            "Half": "Keep the stronger half",
        }
    )
    dump("figure.csv", part, check)
    print(STUDY, q.shape, part.orders_lost.tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--write", action="store_true")
    tables(not p.parse_args().write)
