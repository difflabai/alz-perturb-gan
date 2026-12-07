"""Check source margins, concrete site allocations and paired Brier bounds independently."""

import json
from itertools import product

import numpy as np

from data import ROOT


def main():
    r = json.loads((ROOT / "results.json").read_text())
    hk = json.loads((ROOT / "hong_kong.json").read_text())
    source = json.loads((ROOT / "comparisons.json").read_text())
    pool = np.array(source["pooled"]["changes"])
    hk_rows = np.array(hk["counts"])
    n = np.array(source["oxford"]["completed_cdr"])
    hk_aspirin = np.asarray(hk["baseline_aspirin"])
    hk_capacity = np.column_stack((np.array(hk["randomized"]) - hk_aspirin, hk_aspirin))
    uk_capacity = np.array(source["pooled"]["enrolled"]) - hk_capacity
    assert r["extra_pooled_ratings"] == [7, 4]
    assert r["oxford_final_cdr_counts"] == [[40, 52, 3], [48, 46, 2]]
    for endpoint, idx, sign in (("worsened", 2, 1), ("improved", 0, -1)):
        result = r[endpoint]
        for key, table in result["example_partitions_if_hk_table_unchanged"].items():
            uk, local = (np.array(table[t]) for t in ("oxford", "hong_kong"))
            assert np.array_equal(uk + local, pool) and np.array_equal(
                local.sum(1), hk_rows
            )
            assert np.all((uk >= 0) & (local >= 0))
            assert np.all(local.sum(2) <= hk_capacity) and np.all(
                uk.sum(2) <= uk_capacity
            )
            rates = uk[:, :, idx] / uk.sum(2)
            computed = sign * (rates[0, 0] - rates[1, 0] - rates[0, 1] + rates[1, 1])
            assert np.isclose(computed, table["interaction"])
            assert computed < 0 if key == "minimum" else computed > 0
        # Independently allocate the seven and four additional pooled records across all three categories.
        feasible = []
        for arm, extra in enumerate(r["extra_pooled_ratings"]):
            residual = pool[arm].sum(0) - hk_rows[arm]
            outcomes = []
            for allocation in product(range(extra + 1), repeat=3):
                original = residual - allocation
                if sum(allocation) == extra and min(original) >= 0:
                    assert original.sum() == n[arm]
                    outcomes.append(original[idx])
            feasible.append([min(outcomes), max(outcomes)])
        nested = result["nested_original_records_sensitivity"]
        assert feasible == nested["event_count_bounds"]
        for key in (
            "nested_original_records_sensitivity",
            "direct_oxford_outer_bounds",
        ):
            summary = result[key]
            for name, q in result["forecasts"].items():
                forecasts = np.repeat(q, n)
                base = np.repeat(result["forecasts"]["source_pooled"], n)
                scores, gaps = [], []
                for pair in product(*summary["event_count_bounds"]):
                    measured = np.concatenate(
                        [np.arange(total) < k for total, k in zip(n, pair)]
                    )
                    scores.append(np.mean((measured - forecasts) ** 2))
                    gaps.append(scores[-1] - np.mean((measured - base) ** 2))
                assert np.allclose(
                    [min(scores), max(scores)], summary["scores"][name]["brier"]
                )
                assert np.allclose(
                    [min(gaps), max(gaps)],
                    summary["scores"][name]["minus_source_pooled"],
                )
    assert (
        r["improved"]["direct_oxford_outer_bounds"]["scores"]["primary"][
            "minus_source_pooled"
        ][0]
        > 0
    )
    print(
        "Verified pooled site allocations, nested count ranges and participant-level score identities."
    )


if __name__ == "__main__":
    main()
