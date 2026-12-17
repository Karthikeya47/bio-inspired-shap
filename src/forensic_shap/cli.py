"""The command line: raw FARS archives in, results and website out.

Each step adds its section to one results file, which the website and slides read.
"""

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from forensic_shap import codes, known_answer
from forensic_shap.cohort import EXPECTED_DRIVERS, build_cohort
from forensic_shap.model import encode

TRAIN_UNTIL, TEST_YEAR, EXTRA_YEAR = 2022, 2023, 2024


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="forensic-shap", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    steps = {
        "cohort": (cohort_step, "build the cohort, one row per deceased driver"),
        "known-answer": (known_answer_step, "score the methods on synthetic drivers"),
    }
    for name, (_, text) in steps.items():
        command = commands.add_parser(name, help=text)
        command.add_argument("--data", type=Path, default=Path("data"))
        command.add_argument("--out", type=Path, default=Path("outputs"))
        command.add_argument("--years", type=int, nargs="+", default=list(codes.YEARS))
        command.add_argument(
            "--any-count", action="store_true", help="skip the check on yearly driver counts"
        )
        command.add_argument("--datasets", type=int, default=30, help="synthetic sets per scenario")
        command.add_argument("--people", type=int, default=20_000, help="people per synthetic set")
    args = parser.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    steps[args.command][0](args)


def cohort_step(args: argparse.Namespace) -> None:
    cohort, coverage = build_cohort(args.data, args.years)
    counts = {int(y): int(n) for y, n in cohort.groupby("year").size().items()}  # type: ignore[call-overload]
    if not args.any_count:
        wrong = {y: n for y, n in counts.items() if EXPECTED_DRIVERS[y] != n}
        if wrong:
            sys.exit(f"Unexpected driver counts {wrong}, expected {EXPECTED_DRIVERS}")
    cohort.to_csv(args.out / "cohort.csv", index=False)
    by_crash_type = cohort["crash_type"].value_counts()
    save_section(
        args.out,
        "cohort",
        {
            "drivers": len(cohort),
            "by_year": counts,
            "by_crash_type": {str(k): int(v) for k, v in by_crash_type.items()},
            **coverage,
        },
    )
    print(f"Cohort: {len(cohort):,} drivers")


def known_answer_step(args: argparse.Namespace) -> None:
    cohort = load_cohort(args.out)
    people = encode(cohort[cohort["year"] <= TRAIN_UNTIL])
    print(f"Known-answer test: {args.datasets} synthetic sets per scenario")
    save_section(args.out, "known_answer", known_answer.run(people, args.datasets, args.people))


def load_cohort(out: Path) -> pd.DataFrame:
    path = out / "cohort.csv"
    if not path.exists():
        sys.exit("Run the cohort step first")
    return pd.read_csv(path, keep_default_na=True)


def save_section(out: Path, name: str, section: object) -> None:
    path = out / "results.json"
    results = json.loads(path.read_text("utf-8")) if path.exists() else {}
    results[name] = section
    path.write_text(json.dumps(results, indent=1, allow_nan=False), "utf-8")
