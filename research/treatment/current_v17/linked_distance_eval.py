"""Test whether either numerical or data handling repairs improve estimates."""

import argparse

import numpy as np

from iteration_scope import local_imports, require_local

with local_imports():
    import linked_distance as fit
    import linked_repair_eval as score
    from linked_distance import OUT, publish, read, stamp
require_local(fit, score, score.e)
MAIN = "smooth_3000"


def run(check):
    x, f, d, b = fit.frozen()
    old = read(OUT / "all_predictions.csv").astype({"fold": str})
    t, names = score.table(old[old["size"] == "full"], f, d, "full")
    names.append(score.OLD)
    score.e.full_coverage(t[t.fold != "joint"], x)
    summary, err, info = score.evaluate(t, names, MAIN, "unpaired_3000")
    info["receipt"] = stamp(OUT / "dist.json")
    raw = b[b.method.eq("direct")]
    info["distance"] = {
        "original_fits": len(raw),
        "any_tie_error": int((raw.positive_ties > 0).sum()),
        "larger_initial_variance": int((raw.direct_var > raw.first_var).sum()),
        "smaller_initial_variance": int((raw.direct_var < raw.first_var).sum()),
        "changed_twofold": int(
            (np.abs(np.log2(raw.direct_var / raw.first_var)) >= 1).sum()
        ),
        "used_old_scale": bool(d.scale_calls.gt(0).any()),
    }
    out = {
        "predictions": t,
        "errors": summary,
        "by_drug": err.reset_index(),
        "learning": score.learning(d),
    }

    for k, v in out.items():
        publish(OUT / ("dist_" + k + ".csv"), v, check)
    publish(OUT / "dist_score.json", info, check)
    print(info)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--check", action="store_true")
    run(cli.parse_args().check)
