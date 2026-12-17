"""Show the boundaries of the most consequential new data, including fragile matches."""

import argparse

from human import evidence, thresholds
from recheck import eligible, local, r, readings, states, write


def run(check):
    _, panels = r.inputs()
    observations = r.index(evidence(), "code")
    out = []
    for row in local("groups.csv"):
        if row["kind"] not in {
            "study fraction",
            "total with fraction",
            "context estimate",
        }:
            continue
        item = observations[row["code"]]
        drug = row["key"]
        assert item["key"] == drug
        a, b = float(row["low_free_uM"]), float(row["high_free_uM"])
        assert 0 < a <= b
        # Keep evidence quality distinct from numerical plausibility.
        weights = [("reported mass", 1.0)]
        if item["code"] == "TI1":
            assert item["unit"] == "ng/mL" and item["parent_mass"] == "440.606"
            weights.append(("salt mass scenario", 440.606 / 495.08))
        v = float(item["value"])
        for weight, adjust in weights:
            for stress in (1.0, 0.5):
                lo, hi = a * adjust * stress, b * adjust * stress
                for view in r.VIEWS:
                    data = panels[view, drug]
                    start = thresholds(data)
                    parts = readings(data, view, lo, hi)
                    fits = [j for j in parts if j["high"] is not None]
                    assert bool(fits) == (start is not None and hi >= start)
                    out.append(
                        {
                            "key": drug,
                            "name": item["name"],
                            "code": item["code"],
                            "kind": item["kind"],
                            "basis": row["basis"],
                            "n": item["n"],
                            "mass": weight,
                            "scale": stress,
                            "view": view,
                            "lo_uM": lo,
                            "hi_uM": hi,
                            "first_pair_uM": start,
                            "fraction_of_peak_needed": start / (b * adjust)
                            if start
                            else None,
                            "source_value_needed": start * v / (b * adjust)
                            if start
                            else None,
                            "source_units": item["unit"],
                            "pair_possible": bool(fits),
                            "pair_throughout": len(parts) == len(fits),
                            "direct": states(parts, "direct"),
                            "particle": states(parts, "particle"),
                            "combined": eligible(parts, "agree"),
                        }
                    )
    # The Alzheimer's evidence here consists only of upper limits and other routes.
    if r.STUDY == "alz":
        assert not out
        return
    write("sensitivity.csv", out, check)
    print(r.STUDY, len(out), "coverage scenarios")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    run(p.parse_args().check)
