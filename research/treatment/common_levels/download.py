"""Write one planning row per supported drug and disease with known growth evidence."""

import argparse
from collections import defaultdict

from compare_levels import HERE, STUDY, audit, grid, read_inputs, write


def build(inputs=None, bank=None, choices=None, selected=None):
    rows, data, roster = inputs if inputs is not None else read_inputs()
    bank = bank if bank is not None else grid()
    if choices is None:
        choices = audit.read(HERE / "all_choices.csv")
    plans = [r for r in choices if r["choice"] == "1"]
    together = defaultdict(list)
    for row in plans:
        together[row["key"]].append(row["study"])
    if selected is None:
        selected = audit.read(HERE / "selected.csv")

    def assignment(n, kind):
        return {
            r["key"]: r
            for r in selected
            if r["check"] == kind and r["size"] == str(n) and r["study"] == STUDY
        }

    five = assignment(5, "original")
    five_alt = assignment(5, "alternate")
    two = assignment(2, "original")
    seven = assignment(7, "alternate")

    def values(row):
        return row.get("requested", "") if row else ""

    def rating(r):
        return (int(r["missing"]), -len(together[r["key"]]), r["name"])

    for plan in sorted([r for r in plans if r["study"] == STUDY], key=rating):
        k = plan["key"]
        count = int(plan["missing"])
        main = plan if count == 1 else five[k]
        second = plan if count == 1 else five_alt.get(k)
        full = plan if count == 1 else seven.get(k)
        observed = {s["dose"]: s for s in data[k]}
        probes = {float(s["anchor"]): s for s in bank[k]}
        context = "one estimate"
        if float(plan["peak_low"]) != float(plan["peak_high"]):
            context = "stable across range"
        if int(plan["references"]) > 1:
            context = (
                "same levels"
                if main["same_pair_all"] == "1"
                else "use lower levels"
                if second
                else "pair changes"
            )
        record = {
            "name": plan["name"],
            "key": k,
            "study": STUDY,
            "other_projects": "|".join(d for d in together[k] if d != STUDY),
            "cell": {"copd": "A549", "osteo": "THP1", "alz": "NPC"}[STUDY],
            "missing_gene_levels": count,
            "selected_missing_uM": values(main),
            "two_level_menu_uM": values(two.get(k)),
            "full_grid_missing_uM": values(plan),
            "peak_low_uM": plan["peak_low"],
            "peak_high_uM": plan["peak_high"],
            "sensitivity": context,
            "other_low_uM": plan["check_low"],
            "other_high_uM": plan["check_high"],
            "stable_missing_uM": values(second),
            "stable_full_grid_uM": values(full),
            "inchikey": roster[k]["inchikey"],
        }
        for col in ["high", "low"]:
            level = float(main[col])
            anchor = float(observed[level]["anchor"]) if level in observed else level
            ref = probes[anchor]
            record.update(
                {
                    f"{col}_gene_uM": level,
                    f"{col}_gene_status": "observed" if level in observed else "needed",
                    f"{col}_growth_uM": anchor,
                    f"{col}_growth_ratio": ref["panel"],
                    f"{col}_growth_lung": ref["A549"] if STUDY == "copd" else "",
                }
            )
        if rows[k]["result"] != "Too little data":
            raise ValueError("Unexpected outcome")
        yield record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    write("measurements.csv", list(build()), args.check)
