"""Post-ranking context. Preserve missing measurements and match full chemical keys."""

import argparse

import pandas as pd

from iteration_scope import local_imports, require_local

with local_imports():
    import prior_evaluate as grades
    from prior_rank import HERE, PG, D, P, bank, save
require_local(grades, bank)


def join(data, other, columns, source):
    cols = columns.split()
    if (
        not other.key.str.fullmatch("[A-Z]{14}-[A-Z]{10}-[A-Z]").all()
        or not other.key.is_unique
    ):
        raise ValueError("Non-unique or incomplete structure identifier")
    if set(cols) & set(data) or len(set(cols)) != len(cols):
        raise ValueError("Conflicting measurements")
    add = other[["key"] + cols].assign(**{source: True})
    out = data.merge(add, how="left", on="key", validate="one_to_one")
    out[source] = out[source].eq(True)
    if data.key.tolist() != out.key.tolist():
        raise ValueError("Changed order")
    return out


def evidence(t):
    r = lambda name: bank.read(HERE / (name + ".csv"))
    if D == "alz":
        m = join(
            t,
            r("first/panel").rename(columns={"name": "neuron_substance"}),
            "neuron_substance tau1 tau2 viability1 viability2",
            "initial",
        )
        m = join(
            m,
            r("first/confirmation"),
            "confirm_tau1 confirm_tau2 confirm_viability1 confirm_viability2",
            "confirmation",
        )
        m = join(
            m, r("survival/outcomes"), "survival ab42 ratio peptide joint", "amyloid"
        )
        cols = ["viability1", "viability2", "confirm_viability1", "confirm_viability2"]
        m["ATP_readings"] = m[cols].count(axis=1)
        m["ATP_below_minus_one"] = (
            m[cols].lt(-1).sum(axis=1).where(m.ATP_readings.gt(0))
        )
        return m
    if D == "osteo":
        a = r("../formation_library/outcomes").rename(
            columns={"name": "ALP_name", "code": "ALP_position"}
        )
        return join(
            t,
            a,
            "ALP_name ALP_position exact two_sources primary verified reported",
            "formation",
        )
    if D != "copd":
        raise ValueError("Unknown study")
    # Keep training-only records out of the comparison. No negative call for absence.
    a = r("../mechanisms/panel")
    o = r("../mechanisms/observed")
    b = a[a.test].merge(
        o[["key", "target", "target_outcome", "growth"]],
        on="key",
        validate="one_to_one",
    )
    if len(b) != len(o):
        raise ValueError("Unknown RNA records")
    m = join(
        t,
        b.rename(columns={"key": "chembl", "inchikey": "key", "um": "rna_um"}),
        "chembl rna_um target target_outcome growth",
        "measured_rna",
    )
    c = r("../wider_tests/outcomes")
    return join(
        m,
        c.rename(columns={"outcome": "growth_test", "um": "airway_um"}),
        "airway_um donor1 donor2a growth_test",
        "airway",
    )


def compute():
    a = bank.read(P / "audit.csv")
    t = bank.read(P / "results.csv")
    expected = a[["key", "display", "result"]]
    if not t.key.is_unique or not set(t.key) == set(a.key):
        raise ValueError("Wrong candidates")
    pd.testing.assert_frame_equal(
        t[expected.columns].set_index("key").sort_index(),
        expected.set_index("key").sort_index(),
    )
    steps = {
        "copd": ["743267", "743402"],
        "osteo": ["624132", "624133", "624134"],
        "alz": ["1460", "1463"],
    }[D]
    l = [s + "_call" for s in steps]
    x = t[["key", "display", PG, "result", "product"]].merge(
        a[["key", "sid"] + l], on="key", validate="one_to_one"
    )
    if not x[l].isin(["pass", "fail", "unknown"]).all().all():
        raise ValueError("Unrecognized grade")
    if not x[l].eq("pass").all(axis=1).equals(x.result.eq("pass")):
        raise ValueError("Unexpected outcome")
    x["picked"] = x[PG] <= 5
    counts = []
    for k, g in [("five", x[x.picked]), ("pool", x)]:
        for s in l + ["result"]:
            counts.append(
                {
                    "rows": k,
                    "measure": s,
                    "n": len(g),
                    "passed": g[s].eq("pass").sum(),
                    "unresolved": g[s].eq("unknown").sum(),
                    "failed": g[s].eq("fail").sum(),
                }
            )
    return evidence(x), pd.DataFrame(counts)


def run(check):
    grades.run(True)
    data, counts = compute()
    save(P / "context.csv", data, check)
    save(P / "checks.csv", counts, check)
    print(counts.to_string(index=False))


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__)
    a.add_argument("--check", action="store_true")
    run(**vars(a.parse_args()))
