"""Calculate absolute outcome differences for the additional randomized comparisons."""

import csv
import json
from pathlib import Path

from compare import difference

ROOT = Path(__file__).resolve().parent


def main():
    with (ROOT / "clinical_inputs.csv").open() as stream:
        records = list(csv.DictReader(stream))
    results = []
    for r in records:
        e, n, f, m = [
            int(r[k])
            for k in ("active_events", "active_n", "comparator_events", "comparator_n")
        ]
        if not (0 <= e <= n and 0 <= f <= m and n * m > 0):
            raise ValueError("Invalid endpoint count")
        point, low, high = difference(e, n, f, m)
        results.append(
            dict(
                comparison=r["comparison"],
                endpoint=r["endpoint"],
                active_minus_comparator_per_1000=point * 1000,
                lower95_per_1000=low * 1000,
                upper95_per_1000=high * 1000,
            )
        )

    (ROOT / "clinical_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
