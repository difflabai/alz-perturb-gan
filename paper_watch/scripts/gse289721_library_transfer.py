"""Run the GSE289721 four-library baseline and write its aggregate results."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from alztest.data import load_gse289721
from alztest.gse289721_transfer import evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout", choices=("library", "experiment"), default="library")
    args = parser.parse_args()
    matrix = load_gse289721()
    libraries = set(matrix.obs["library"].astype(str))
    if libraries != {"SS001", "SS002", "AS001", "AS002"}:
        raise ValueError(f"the four published GSE289721 libraries are required, found {sorted(libraries)}")
    result = evaluate(matrix, holdout=args.holdout)
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
