"""Run only affected pairs with the previously isolated precision check."""

import argparse
import sys
from pathlib import Path

from iteration_scope import local_imports, require_local

with local_imports():
    import rank_transfer_precision as guard
require_local(guard)


def run(args):
    guard.prepare(args.wheel, args.root, "precision", args.prepare)
    if args.parent is None:
        if not args.prepare or args.output or args.index:
            raise ValueError("Require release receipts")
        return
    if args.output is None or args.parent.resolve() == args.output.resolve():
        raise ValueError("Use a separate folder")
    sys.path.insert(0, str(args.root.resolve()))
    with local_imports():
        import preference_fit as h
    require_local(h)
    from particlegan._unified_v17 import prior

    if Path(prior.__file__).resolve() != (args.root / guard.patch.MODULE).resolve():
        raise ValueError("Wrong diagnostic")
    h.setup()
    tasks = list(h.selected(not args.no_synthetic, args.index, args.parent))
    for task in tasks:
        h.train(args.output, *task, parent=args.parent)
    print(len(tasks), "training runs checked")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    cli.add_argument("--wheel", required=True, type=Path)
    cli.add_argument("--prepare", action="store_true")
    cli.add_argument("--no-synthetic", action="store_true")
    cli.add_argument("--parent", type=Path)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--index", type=int, nargs="+")
    run(cli.parse_args())
