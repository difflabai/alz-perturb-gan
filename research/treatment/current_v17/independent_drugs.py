"""Apply the two single-class fits to the frozen exposures. Keep guardrails unchanged."""

import argparse

import pandas as pd

from contrast import alternative
from drugs import HERE, compute, references_for, report


def check(cap):
    replacement = alternative(HERE).reset_index()

    def references(profile, _):
        return references_for(profile, replacement)

    prefix = "long_" if cap == 8192 else ""
    rerun = compute(cap, references=references)
    result = {}
    for k, df in rerun.items():
        prev = pd.read_csv(HERE / (prefix + k + ".csv"))
        if k == "guardrails":
            cols = list(df.columns)
            keep = df.method.ne("v17")
        else:
            cols = [
                s for s in df if "v17" not in s and "all" not in s and s != "eligible"
            ]
            keep = df.index
        pd.testing.assert_frame_equal(
            df.loc[keep, cols],
            prev.loc[keep, cols],
            check_dtype=False,
            rtol=1e-6,
            atol=1e-7,
        )
        if k in ("guardrails", "decision", "drug_pairs"):
            z = df.rename(columns=lambda s: s.replace("v17", "separate"))
            if k == "guardrails":
                z = z.copy()
                z["method"] = z.method.replace({"v17": "separate"})
                print(cap, z.to_string(index=False))
            result["independent_" + prefix + k] = z
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for n in [320, 8192]:
        report(check(n), args.write)
