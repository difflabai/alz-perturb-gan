"""Extract complete diploid dosages at 2_127135234_C_T from the release VCF."""
import argparse
import csv
import gzip
from pathlib import Path


def read_variant(lines):
    samples = []
    for line in lines:
        if line.startswith("#CHROM"):
            samples = line.rstrip().split("\t")[9:]
        elif samples and line.startswith("2\t127135234\t"):
            fields = line.rstrip().split("\t")
            if fields[3:5] != ["C", "T"]:
                continue
            if len(fields) != len(samples) + 9 or len(samples) != len(set(samples)):
                raise ValueError("Inconsistent sample columns")
            gt_index = fields[8].split(":").index("GT")
            rows = []
            for name, field in zip(samples, fields[9:]):
                alleles = field.split(":")[gt_index].replace("|", "/").split("/")
                if "." in alleles:
                    continue
                if len(alleles) != 2 or not set(alleles) <= {"0", "1"}:
                    raise ValueError(f"Invalid diploid biallelic genotype for {name}")
                rows.append((name, alleles.count("1")))
            return rows
    raise ValueError("Missing biallelic 2_127135234_C_T record")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("vcf", type=Path, nargs="?", default=Path("data/microglia_samples.vcf.gz"))
    parser.add_argument("output", type=Path, nargs="?", default=Path("data/perez_bin1_genotypes.csv"))
    args = parser.parse_args()
    with gzip.open(args.vcf, "rt") as source:
        rows = read_variant(source)
    with args.output.open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("donor_id", "bin1_dosage"))
        writer.writerows(rows)
    print(f"Wrote {len(rows)} complete donor genotypes")
