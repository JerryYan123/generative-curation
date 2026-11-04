# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""CLI of the snapshot tool (see ``tools/snapshot/__init__.py``).

PYTHONPATH=src:. python -m tools.snapshot rebuild [--family F ...] --out DIR [--wandb-env FILE]
PYTHONPATH=src:. python -m tools.snapshot verify --out DIR
"""

import argparse
import logging
from pathlib import Path

from google.cloud import storage

from generative_curation.recompute.parity import FamilyResult, Match, write_result
from tools.snapshot.families import FAMILIES, Stores, claims_snapshot, cutoff_checks
from tools.snapshot.verify import bundle_index, compare, verify_dir, write_files

logger = logging.getLogger("tools.snapshot")
# Derived from the files the sec5 families write, so it runs last, on the same --out.
CLAIMS = "sec5_claims_snapshot"


def summary(result: FamilyResult) -> str:
    diffs = [c for c in result.checks if c.match is Match.DIFF]
    lines = [f"{result.family}: {result.match.value} {result.counts()}"]
    lines += [f"  DIFF {c.name}: {c.reason or c.computed}" for c in diffs[:10]]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m tools.snapshot", description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rebuild", help="rebuild families from the live stores and compare them with the bundle")
    p.add_argument("--family", choices=[*FAMILIES, CLAIMS], nargs="+", default=[*FAMILIES, CLAIMS])
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--wandb-env", type=Path, help="a .env file with WANDB_API_KEY (default: W&B's own login)")
    p = sub.add_parser("verify", help="re-check the files of an earlier rebuild against the bundle")
    p.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")

    index = bundle_index()
    results_dir = args.out / "results"
    if args.cmd == "verify":
        result = verify_dir(args.out, index)
        write_result(result, results_dir)
        print(summary(result))
        return 1 if result.match is Match.DIFF else 0
    stores = Stores(storage.Client(), args.wandb_env)
    results = [FamilyResult("cutoffs", [], {}, cutoff_checks())]
    for family in args.family:
        logger.info("rebuilding %s", family)
        rebuild = claims_snapshot(stores, args.out) if family == CLAIMS else FAMILIES[family](stores)
        write_files(rebuild, args.out)
        results.append(compare(rebuild, index))
    for result in results:
        write_result(result, results_dir)
        print(summary(result))
    return 1 if any(r.match is Match.DIFF for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
