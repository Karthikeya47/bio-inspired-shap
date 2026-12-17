"""The command line: raw FARS archives in, results and website out."""

import argparse
import sys
from pathlib import Path

import pandas as pd

from forensic_shap import codes
from forensic_shap.cohort import EXPECTED_DRIVERS, build_cohort


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="forensic-shap", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    cohort = commands.add_parser("cohort", help="write the cohort, one row per deceased driver")
    for command in (cohort,):
        command.add_argument("--data", type=Path, default=Path("data"))
        command.add_argument("--out", type=Path, default=Path("outputs"))
        command.add_argument("--years", type=int, nargs="+", default=list(codes.YEARS))
        command.add_argument(
            "--any-count", action="store_true", help="skip the check on yearly driver counts"
        )
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    _cohort(args)


def _cohort(args: argparse.Namespace) -> tuple[pd.DataFrame, dict]:
    cohort, coverage = build_cohort(args.data, args.years)
    if not args.any_count:
        counts = cohort.groupby("year").size()
        wrong = {y: int(n) for y, n in counts.items() if EXPECTED_DRIVERS[y] != n}  # type: ignore[index]
        if wrong:
            sys.exit(f"Unexpected driver counts {wrong}, expected {EXPECTED_DRIVERS}")
    cohort.to_csv(args.out / "cohort.csv", index=False)
    print(f"Cohort: {len(cohort):,} drivers, coverage {coverage}")
    return cohort, coverage
