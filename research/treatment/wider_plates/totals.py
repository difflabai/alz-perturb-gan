"""Count each catalog record once per study. Preserve all measured levels separately."""

from evidence import CELL, dataset, read, save
from selection import e


def steps(check=True):
    src, calib, _ = dataset()
    ds = e.index(read("drugs.csv.gz"))
    if ds.keys() != src.keys():
        raise ValueError("enrollment")
    l = read("summaries.csv.gz")
    w = read("windows.csv.gz")
    p = e.index(r for r in read("blood.csv") if r["basis"] == "main")
    q = read("earlier.csv")
    h = read("historical.csv")
    if set(p) != {k for k, a in ds.items() if a["main_low"]}:
        raise ValueError("main")
    out = []
    for name in ("all", "history", "other"):
        selected = {k for k, a in src.items() if name == "all" or a["group"] == name}
        d = [ds[k] for k in selected]
        u = [r for r in l if r["key"] in selected]
        windows = [r for r in w if r["key"] in selected]
        a = [r for r in p.values() if r["key"] in selected]
        rep = [r for r in a if r["repeat"] != ""]
        old = [r for r in q if r["key"] in selected]
        hist = [r for r in h if r["id"] in selected]
        signal = [r for r in windows if r["repeat"] == "1"]

        def yes(rows, col):
            return sum(r[col] == "1" for r in rows)

        def drugs(rows):
            return len({r["key"] for r in rows})

        out.append(
            {
                "group": name,
                "screened": len(d),
                "calibration": len(selected & calib.keys()),
                "measured": drugs(u),
                "counts_above_zero": sum(int(r["levels"]) > 0 for r in d),
                "held_levels": sum(int(r["on_hold"]) for r in d),
                "levels": len(u),
                "usable_plates": sum(int(r["n"]) for r in u),
                "added_levels": yes(u, "added"),
                "added_repeated": sum(
                    r["added"] == "1" and int(r["n"]) >= 2 for r in u
                ),
                "drugs_with_extra": sum(int(r["recovered"]) > 0 for r in d),
                "with_limit": sum(bool(r["main_peak"]) for r in d),
                "one_or_more": sum(bool(r["main_high"]) for r in d),
                "had_pair": yes(d, "had_pair"),
                "added_pairs": yes(d, "pair_added"),
                "lost_pairs": sum(
                    r["had_pair"] == "1" and not r["main_low"] for r in d
                ),
                "changed": sum(r["same_levels"] == "0" for r in d),
                "in_range": len(a),
                "average": yes(a, "average"),
                "pg_average": yes(a, "pg_average"),
                "both_repeated": len(rep),
                "calibration_in_range": yes(a, "calibration"),
                "average_with_repeats": yes(rep, "average"),
                "split": yes(rep, "split"),
                "every_plate": yes(rep, "repeat"),
                "pg_every_plate": yes(rep, "pg_repeat"),
                "controls": sum(r["adjusted"] != "" for r in rep),
                "adjusted": yes(rep, "adjusted"),
                "growth_comparable": sum(r["growth"] != "unknown" for r in rep),
                "growth_clear": sum(r["growth"] == "clear" for r in rep),
                "older_pairs": len(old),
                "older_average": yes(old, "average"),
                "older_split": yes(old, "split"),
                "older_repeat": yes(old, "repeat"),
                "any_pair": drugs(windows),
                "possible_pairs": len(windows),
                "both_plates": drugs(r for r in windows if r["repeat"] != ""),
                "any_average": drugs(r for r in windows if r["average"] == "1"),
                "any_average_clear": drugs(
                    r for r in windows if r["average"] == "1" and r["growth"] == "clear"
                ),
                "any_repeat": drugs(signal),
                "repeat_pairs": len(signal),
                "any_repeat_pg": drugs(r for r in windows if r["pg_repeat"] == "1"),
                "both_views": drugs(r for r in signal if r["pg_repeat"] == "1"),
                "repeat_adjusted": drugs(r for r in signal if r["adjusted"] == "1"),
                "any_repeat_clear": drugs(r for r in signal if r["growth"] == "clear"),
                "repeated_in_calibration": drugs(
                    r for r in signal if r["calibration"] == "1"
                ),
                "ranked": len(hist),
                "ranked_known": sum(r["outcome"] != "unknown" for r in hist),
                "ranked_hit": sum(r["outcome"] == "pass" for r in hist),
                "ranked_all": yes(hist, "all_plates"),
            }
        )
    for a in out:
        if (
            a["measured"] != a.pop("counts_above_zero")
            or a["in_range"] != a["had_pair"] + a["added_pairs"] - a["lost_pairs"]
        ):
            raise ValueError("tallies")
    if any(out[0][k] != out[1][k] + out[2][k] for k in out[0] if k != "group"):
        raise ValueError("overlap")
    save("counts.csv", out, check)
    print(CELL, out[0]["measured"], out[0]["in_range"], out[0]["any_repeat_clear"])
    return out


if __name__ == "__main__":
    steps(e.checkarg())
