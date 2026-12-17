"""Find genuine and checkable comparisons from the plate map, without results."""

import argparse
from collections import Counter, defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from scipy.sparse.csgraph import connected_components

from catalog import STUDY, inventory, order, panel, save


def references(refs):
    drug = defaultdict(set)
    for r in refs.itertuples():
        if r.controls >= 4:
            drug[r.key].add(r.rna_plate)
    return {k: sorted(s) for k, s in sorted(drug.items()) if len(s) > 1}


class Graph:
    def __init__(self, refs, hide):
        self.refs = {k: [p for p in pp if p != hide] for k, pp in refs.items()}
        self.refs = {k: pp for k, pp in self.refs.items() if len(pp) > 1}
        self.at = defaultdict(set)
        for k, pp in self.refs.items():
            for p in pp:
                self.at[p].add(k)
        self.index = {p: i for i, p in enumerate(sorted(self.at))}
        n = len(self.index)
        self.gram = np.eye(n)
        for pp in self.refs.values():
            ix = [self.index[p] for p in pp]
            self.gram[np.ix_(ix, ix)] += np.eye(len(ix)) - 1 / len(ix)
        _, labels = connected_components(self.gram, directed=False)
        self.component = dict(zip(self.index, labels))
        self.counts = Counter(labels)
        assert hide not in self.index

    def solve(self, dose, values):
        rhs = np.zeros((len(self.index), 4))
        for k, pp in self.refs.items():
            x = np.array([values[k, dose, p] for p in pp])
            rhs[[self.index[p] for p in pp]] += x - x.mean(axis=0)
        offsets = np.linalg.solve(self.gram, rhs)
        return dict(zip(self.index, offsets))


def choose(rows, k, h, g):
    # rows preserves the frozen plate order.
    return sorted(
        (p for p, r in rows[k].items() if p != h and r.controls >= 4 and p in g.index),
        key=lambda p: (p in rows[1 - k], order(p)),
    )


def pick(rows, hide, graph, cell=None):
    left, right = (choose(rows, k, hide, graph) for k in (0, 1))
    for p in left:
        for q in right:
            if p != q and graph.component[p] == graph.component[q]:
                if cell and (rows[0][p].cell != cell or rows[1][q].cell != cell):
                    continue
                return p, q
    return None


def build(b, dev, test):
    checked = []
    missing = []
    lost = []
    by_level = {j: sub for j, sub in dev.groupby("pert_dose")}
    for a in (dev[dev.pert_dose.eq(10)], test):
        for (fold, dose), sub in a.groupby(["fold", "pert_dose"]):
            pool = by_level.get(dose, dev.iloc[0:0])
            pool = pool[pool.fold.ne(fold)]
            mapping = {name: references(t) for name, t in pool.groupby("cell")}
            records = defaultdict(dict)
            for r in sub.itertuples():
                records[r.key][r.rna_plate] = r
            cells = {
                k: {r.cell for r in group.values()} for k, group in records.items()
            }
            info = {k: next(iter(group.values())) for k, group in records.items()}
            graphs = {}

            def graph(cell, hide, graphs=graphs, mapping=mapping):
                if (cell, hide) not in graphs:
                    graphs[cell, hide] = Graph(mapping.get(cell, {}), hide)
                return graphs[cell, hide]

            freq = Counter()
            for i, j in combinations(sorted(records), 2):
                if info[i].family == info[j].family or not cells[i] & cells[j]:
                    continue
                freq["eligible"] += 1
                rows = records[i], records[j]
                common = rows[0].keys() & rows[1].keys()
                fit = info[i].fit and info[j].fit
                clear = info[i].clear and info[j].clear
                if common:
                    freq["together"] += 1
                    h = min(common, key=order)
                    cell = rows[0][h].cell
                    if rows[1][h].cell != cell:
                        raise ValueError("Target cell")
                    if (
                        min(map(len, rows)) < 2
                        or len(rows[0].keys() | rows[1].keys()) < 3
                    ):
                        continue
                    g = graph(cell, h)
                    s = pick(rows, h, g, cell)
                    if not s:
                        continue
                    freq["checked"] += 1
                else:
                    if fold != -1:
                        continue
                    h = ""
                    options = []
                    for cell in sorted(cells[i] & cells[j]):
                        g = graph(cell, h)
                        s = pick(rows, h, g, cell)
                        if s:
                            options.append((order(s[0]), order(s[1]), cell, s))
                    if not options:
                        continue
                    _, _, cell, s = min(options)
                    g = graph(cell, h)
                    freq["new"] += 1
                p, q = s
                x = rows[0][p]
                y = rows[1][q]
                if (
                    x.cell != y.cell
                    or x.cell != cell
                    or x.project == ""
                    or y.project == ""
                ):
                    raise ValueError("Sources")
                entry = {
                    "fold": fold,
                    "dose": dose,
                    "cell": cell,
                    "left": i,
                    "right": j,
                    "left_family": info[i].family,
                    "right_family": info[j].family,
                    "a": p,
                    "b": q,
                    "fit": fit,
                    "clear": clear,
                    "plates": g.counts[g.component[p]],
                    "direct": len(g.at[p] & g.at[q]),
                }
                if common:
                    target = rows[0][h]
                    moved = all(
                        set(r.positions.split("|")).isdisjoint(
                            u[h].positions.split("|")
                        )
                        for r, u in zip([x, y], rows)
                    )
                    checked.append(
                        dict(
                            **entry,
                            held=h,
                            shared=len(common),
                            moved=moved,
                            different=target.project not in [x.project, y.project],
                            exclusive=p not in common and q not in common,
                        )
                    )
                else:
                    missing.append(entry)
            lost.append(
                dict(
                    fold=fold,
                    dose=dose,
                    **{k: freq[k] for k in ("eligible", "together", "checked", "new")},
                )
            )
    return pd.DataFrame(checked), pd.DataFrame(missing), pd.DataFrame(lost)


def make(check=False):
    b = panel()
    dev = inventory(b, True)
    test = inventory(b, False)
    a, x, l = build(b, dev, test)
    for name, t in [("pairs", a), ("unpaired", x)]:
        if len(t):
            if (
                t.duplicated(["left", "right", "dose"]).any()
                or (t.left_family == t.right_family).any()
                or (t.a == t.b).any()
                or not (t.left < t.right).all()
            ):
                raise ValueError("Pair mismatch")
            print(
                STUDY,
                name,
                t.groupby(["fold", t.dose.eq(10)]).size().to_dict(),
                len(t[t.fit]),
                len(t[t.fit & t.clear]),
            )
        save(name + ".csv.gz", t, check)
    save("coverage.csv", l, check)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    make(p.parse_args().check)
