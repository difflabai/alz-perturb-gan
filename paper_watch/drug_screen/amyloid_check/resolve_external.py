"""Refresh the unique-name PubChem snapshot for both published libraries."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

from paper_watch.drug_screen.market_registry import resolver

HERE = Path(__file__).resolve().parent


def main(cache):
    nishioka = pd.read_csv(HERE / "nishioka_s1.csv")
    bassil = pd.read_csv(HERE / "bassil_library.csv")
    # These labels contain a synonym, stock-solution description, or punctuation.
    aliases = {
        "Saracatinib (AZD0530)": "Saracatinib",
        "SU 11248": "sunitinib malate",  # Tocris 3768
        "ISR Inhibitor, ISRIB": "1597403-47-8",  # Calbiochem 509584
        "Bongkrekic acid solution": "Bongkrekic acid",
    }
    names = {name: aliases.get(name, name) for name in bassil.chemical}
    names.update(dict(zip(nishioka.chemical, nishioka.lookup_name)))
    cache.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(resolver(cache), names.values()))
    frame = pd.DataFrame(rows)
    frame.insert(0, "chemical", list(names))
    frame.to_csv(HERE / "pubchem.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    main(parser.parse_args().cache)
