"""Replay protocol names and reported group names with collisions blocked."""

import argparse
import gzip
import sys
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from roster import ROOT, index, read, save


def replay(cache):
    sys.path.insert(0, str(ROOT / "other_trials"))
    import freeze
    import labels
    import search

    prior = search.HERE
    old = index(labels.readzip("groups"), "trial", "key")
    essential = index(read("other_trials/frozen.csv"), "trial", "key")
    held = index(read("available_peaks/ambiguous.csv"), "trial", "key")
    with TemporaryDirectory() as tmp, ExitStack() as stack:
        dest = Path(tmp)
        (dest / "aliases.csv").write_bytes((prior / "aliases.csv").read_bytes())
        for mod in [search, labels]:
            stack.enter_context(patch.object(mod, "HERE", dest))

        def write(name, rows, cols):
            with gzip.open(dest / (name + ".csv.gz"), "wb") as out:
                out.write(search.pack(rows, cols))

        _, pro, hits, titles = search.summarize(cache)
        write("protocols", pro, ["trial"])
        write("links", hits, ["trial", "key"])
        _, groups, measures = labels.collect(cache)
        write("groups", groups, ["trial", "key"])
        selected, ctrl = freeze.freeze()
        new = index(groups, "trial", "key")
        if set(essential) != {(r["trial"], r["key"]) for r in selected}:
            raise ValueError("Check changed comparison set")
        if set(new) - set(old) or (set(old) - set(new)) - set(held):
            raise ValueError("Unexpected change")
        if any(
            set(r["terms"].split("|")) & set(held[k]["hold"].split("|"))
            for k, r in new.items()
            if k in held
        ):
            raise ValueError("Ambiguous name still counted")
        if any(old[k]["terms"] != r["terms"] for k, r in new.items() if k not in held):
            raise ValueError("Changed name outside review")
        for k, r in held.items():
            after = new.get(k, {})
            yield {
                **r,
                "still_linked": int(bool(after)),
                "field_after": after.get("field", ""),
                "remaining_terms": after.get("terms", ""),
            }
        print(
            "source",
            len(pro),
            len(hits),
            len(titles),
            len(groups),
            len(measures),
            len(selected),
            len(ctrl),
        )


def validate():
    records = read("available_peaks/after_names.csv")
    affected = index(read("available_peaks/ambiguous.csv"), "trial", "key")
    if set(affected) != set(index(records, "trial", "key")):
        raise ValueError("Missing name decisions")
    for row in records:
        orig = affected[row["trial"], row["key"]]
        if any(row[k] != v for k, v in orig.items()):
            raise ValueError("Changed name evidence")
        if row["still_linked"] != str(int(bool(row["remaining_terms"]))):
            raise ValueError("No supporting name")
        if set(row["remaining_terms"].split("|")) & set(orig["hold"].split("|")):
            raise ValueError("Stale alias")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if a.cache:
        from collisions import HITS

        save(
            "after_names.csv",
            list(replay(a.cache)),
            a.check,
            [*HITS, "still_linked", "field_after", "remaining_terms"],
        )
    validate()
