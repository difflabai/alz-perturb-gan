"""Follow up on how the way we summarize the generated pairs affects error."""

import argparse

import numpy as np
import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import other_trials_eval as ev
    from other_trials_fit import OUT, publish, read
require_local(ev)


def inspect(t):
    groups = sorted(set(t.key))
    weights = np.random.default_rng(20261221).multinomial(
        len(groups), [1 / len(groups)] * len(groups), 10000
    )

    def line(name):
        q = t[t.x != 0]
        value = np.median(q[name] / q.x)
        np.testing.assert_allclose(t.x * value, t[name], rtol=1e-10, atol=1e-12)
        return value

    def err(name):
        return (t[name] - t.y).abs().groupby(t.key).mean().reindex(groups)

    simple = err("origin")
    learned = err("smooth_linear_3000")
    delta = learned - simple
    if len(groups) < 2 or not np.isfinite(delta).all():
        raise ValueError("Incomplete groups")
    lo, hi = np.quantile((weights @ delta.to_numpy()) / len(groups), [0.025, 0.975])
    left = (delta.sum() - delta) / (len(delta) - 1)
    return {
        "groups": len(groups),
        "real_slope": line("origin"),
        "generated_slope": line("smooth_linear_3000"),
        "real_mae": simple.mean(),
        "generated_mae": learned.mean(),
        "difference": delta.mean(),
        "lower": lo,
        "upper": hi,
        "omissions_ahead": int((left < 0).sum()),
        "min_omitted": left.min(),
        "max_omitted": left.max(),
    }


def follow(check):
    ev.run(True)
    pred = read(OUT / "predictions.csv")
    rows = [dict(scope=s, **inspect(t)) for s, t in pred.groupby("scope")]
    publish(OUT / "slopes.csv", pd.DataFrame(rows), check)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    follow(cli.parse_args().check)
