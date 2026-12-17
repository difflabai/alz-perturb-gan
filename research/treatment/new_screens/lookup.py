"""One row per relevant medicine, including failed and incomplete comparisons."""

import argparse

from common import emit, read


def lookup():
    x = read("levels.csv.gz")
    x = x[x.eligible & x.specified & x.dose.le(10)]
    r = read("comparisons.csv.gz")
    pairs = r[r.rule.eq("lower")]
    table = x[["key", "name", "result"]].drop_duplicates("key").sort_values("name")
    signals = x[x.within]
    choices = pairs[pairs.panel.isin(["U2", "HEP", "MCF", "T"]) & pairs.complete]
    exact = pairs[pairs.panel.eq("paired")].set_index("key")
    close = pairs[pairs.panel.eq("near") & pairs.complete]
    assert exact.index.is_unique and not choices.pass_direct.any()
    table["missing_before"] = table.result.eq("Too little data")
    table["levels_in_blood_range"] = (
        table.key.map(signals.groupby("key").dose.nunique()).fillna(0).astype(int)
    )
    table["two_levels_in_one_screen"] = table.key.isin(choices.key)
    table["two_levels_in_both"] = table.key.isin(exact[exact.complete].index)
    table["both_if_rounding_allowed"] = table.key.isin(close.key)
    table["both_low_uM"] = table.key.map(exact.low1)
    table["both_high_uM"] = table.key.map(exact.high1)
    table["same_sample_id"] = table.key.map(exact.same_stock)
    table["earlier_tests_at_both"] = table.key.map(exact.same_level)
    table["screens"] = table.key.map(choices.groupby("key").panel.agg(" ".join))
    table["gene_result_in_one_screen"] = table.two_levels_in_one_screen.map(
        {True: "No repeat at both levels", False: "Too few usable levels"}
    )
    table["two_screen_result"] = table.two_levels_in_both.map(
        {True: "No repeat at both levels", False: "Too few usable levels"}
    )
    table.loc[table.key.isin(exact[~exact.complete].index), "two_screen_result"] = (
        "Sample quality warning"
    )
    return table.rename(columns={"result": "original_result"}).sort_values(
        ["missing_before", "two_levels_in_one_screen", "two_levels_in_both", "name"],
        ascending=[False, False, False, True],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    emit("lookup.csv", lookup(), p.parse_args().check)
