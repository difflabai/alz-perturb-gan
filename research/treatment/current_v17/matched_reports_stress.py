"""Post hoc check. Can a single added or removed case erase the descriptive lead?"""

import argparse
import json
from pathlib import Path

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import matched_reports_eval as e
require_local(e)
P, read, publish, stamp = e.P, e.read, e.publish, e.stamp
OUT = ("stress_trials", "stress_pairs", "stress_summary")
LOCK = P / "stress.json"


def classify(a, b, n, c, d, m):
    if not (0 <= a <= b <= n and 0 <= c <= d <= m and n > 0 and m > 0):
        raise ValueError("Check envelopes")
    return -1 if b * m < c * n else 1 if a * m > d * n else 0


def change(a, b, n, c, d, m):
    # Keep denominator fixed. Opposing changes to two groups are not a single case.
    leader = classify(a, b, n, c, d, m)
    if leader == -1:
        add = (c * n - b * m + m - 1) // m
        remove = (c * n - b * m + n - 1) // n
        return min(add, remove)
    if leader == 1:
        return change(c, d, m, a, b, n)
    return 0


def options(a, b, n, c, d, m):
    # Shift a single person's outcome if possible. Keep all overlap configurations.
    yield classify(a, b, n, c, d, m)
    if b < n:
        yield classify(a + 1, b + 1, n, c, d, m)
    if a > 0:
        yield classify(a - 1, b - 1, n, c, d, m)
    if d < m:
        yield classify(a, b, n, c + 1, d + 1, m)
    if c > 0:
        yield classify(a, b, n, c - 1, d - 1, m)
    # At a boundary only a subset of the feasible counts can take the edit.
    if b == n and a < n:
        yield classify(a + 1, n, n, c, d, m)
    if a == 0 and b > 0:
        yield classify(0, b - 1, n, c, d, m)
    if d == m and c < m:
        yield classify(a, b, n, c + 1, m, m)
    if c == 0 and d > 0:
        yield classify(a, b, n, 0, d - 1, m)


def choose(signs):
    z = set(signs) - {0}
    return next(iter(z)) if len(z) == 1 else 0


def assess(frame):
    if frame.duplicated(["trial", "measure"]).any():
        raise ValueError("Repeated choice")
    trials = []
    pairs = []
    for (first, second, measure), g in frame.groupby(
        ["first", "second", "measure"], sort=False
    ):
        values = {}
        mapping = {-1: first, 1: second, 0: ""}
        for r in g.itertuples():
            n = None
            if r.status == "complete":
                vals = [int(float(getattr(r, col))) for col in e.LIMITS]
                n = change(*vals)
                test = list(options(*vals))
                if (n == 1) != (test[0] != 0 and len(set(test)) > 1):
                    raise ValueError("One-case check failed")
                values[r.trial] = test
            else:
                values[r.trial] = [0]
            if mapping[values[r.trial][0]] != r.winner:
                raise ValueError("Registry direction changed")
            trials.append(
                {
                    "trial": r.trial,
                    "measure": measure,
                    "first": first,
                    "second": second,
                    "observed": r.winner,
                    "changes_to_erase": n,
                    "stable": r.winner if n and n > 1 else "",
                }
            )
        old = choose(v[0] for v in values.values())
        all_signs = {
            choose(x if j == k else vv[0] for j, vv in values.items())
            for k, v in values.items()
            for x in v
        }
        pairs.append(
            {
                "first": first,
                "second": second,
                "measure": measure,
                "observed": mapping[old],
                "stable": mapping[old] if len(all_signs) == 1 else "",
                "can_reverse": (-old in all_signs and old != 0),
                "can_erase": (0 in all_signs and old != 0),
            }
        )
    return pd.DataFrame(trials), pd.DataFrame(pairs)


def stats(v, unit):
    for name, raw in v.groupby("measure", sort=False):
        z = raw[raw.stable.ne("")]
        yield dict(
            unit=unit,
            measure=name,
            previous=int(raw.observed.ne("").sum()),
            remain=len(z),
            lost=int(raw.observed.ne("").sum()) - len(z),
            **{k: int(z[k].eq(z.stable).sum()) for k in e.METHODS if k != "coin"},
        )


def study():
    proof = json.loads(e.LOCK.read_text())
    if any(stamp(e.HERE / k) != v for k, v in proof["files"].items()):
        raise ValueError("Changed primary result")
    data = read(P / "trial_errors.csv")
    old = read(P / "pairs.csv")
    live = old[old.stage.eq("combined")]
    t, pairs = assess(data)
    p = pairs.merge(live, on=["first", "second", "measure"], validate="1:1")
    if not p.observed.equals(p.winner) or len(p) != len(live):
        raise ValueError("Wrong pair aggregation")
    v = t.merge(data, on=["trial", "measure", "first", "second"], validate="1:1")
    return [t, pairs, pd.DataFrame([*stats(v, "trial"), *stats(p, "pair")])]


def run(check):
    tables = study()
    files = [P / (k + ".csv") for k in OUT]
    for t, f in zip(tables, files, strict=True):
        publish(f, t, check)
    publish(LOCK, {p.name: stamp(p) for p in [*files, e.LOCK, Path(__file__)]}, check)
    print(e.D, tables[-1].to_string(index=False))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
