"""Use the earlier trial labels and uncertainty calculations unchanged."""

import argparse

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import full_rank as r
    from full_rank import HERE, MAIN, D, P, prior, publish, read, stamp
with local_imports():
    import second_gene_eval as ev
require_local(r, ev, prior)


def required(methods):
    b = methods[methods.panel.eq("daily")]
    q = list(b.loc[b.source.eq("prior"), "method"])
    if len(q) != (46 if D == "alz" else 42) or prior.MAIN not in q:
        raise ValueError("Missing control")
    return q + [
        "decoded_direct",
        "decoded_projected",
        "short_generated",
        "signs_generated",
    ]


def previous(frame):
    earlier = read(prior.P / "summary.csv")
    keys = ["panel", "method"]
    revised = frame.set_index(keys, verify_integrity=True)
    a = earlier.set_index(keys, verify_integrity=True)
    if len(a) != sum((46 if D == "alz" else 42, 36)):
        raise ValueError("Missing earlier scores")
    b = revised.loc[a.index]
    pd.testing.assert_series_equal(a.picks, b.picks)
    for col in a:
        if col != "picks":
            pd.testing.assert_series_equal(
                pd.to_numeric(a[col]),
                pd.to_numeric(b[col]),
                check_dtype=False,
                atol=1e-12,
                rtol=0,
            )


def run(check):
    ranks, methods = r.frozen()
    results = ev.evaluate(ranks, methods, MAIN, required(methods), r.ROUNDS, check)
    previous(results["summary.csv"])
    for file in (
        HERE / "full_eval.py",
        HERE / "second_gene_eval.py",
        prior.P / "summary.csv",
        P / "lock.json",
    ):
        results["sources.json"][str(file.relative_to(HERE.parents[1]))] = stamp(file)
    for key, val in results.items():
        publish(P / key, val, check)
    print(D, results["decision.json"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    run(**vars(p.parse_args()))
