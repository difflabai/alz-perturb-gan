"""Extract complete diploid dosages at 2_127135234_C_T from the release VCF."""
import argparse
import csv
import gzip
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from alztest.data import read_bin1_variant


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vcf", type=Path, nargs="?", default=Path("data/microglia_samples.vcf.gz"))
    parser.add_argument("output", type=Path, nargs="?", default=Path("data/perez_bin1_genotypes.csv"))
    args = parser.parse_args()
    with gzip.open(args.vcf, "rt") as source:
        rows = read_bin1_variant(source)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("donor_id", "bin1_dosage"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} complete donor genotypes")
