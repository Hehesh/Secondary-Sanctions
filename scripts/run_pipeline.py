from __future__ import annotations

import argparse
import subprocess
import sys

from common import SANCTIONS_DIR


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run the sanctions analysis pipeline in a readable order. "
            "By default this rebuilds the local analysis products from prepared inputs."
        )
    )
    parser.add_argument(
        "--python",
        default=sys.executable,
        help="Python interpreter used to invoke each step.",
    )
    parser.add_argument(
        "--with-network-refresh",
        action="store_true",
        help="Also run the scraper and FX fetch steps before rebuilding local analysis outputs.",
    )
    parser.add_argument(
        "--skip-sentiment",
        action="store_true",
        help="Skip rules-based sentiment scoring.",
    )
    parser.add_argument(
        "--skip-daily-signals",
        action="store_true",
        help="Skip daily aggregation of scored announcement files.",
    )
    parser.add_argument(
        "--skip-fx-regressions",
        action="store_true",
        help="Skip daily-signal FX regressions and chart formatting.",
    )
    parser.add_argument(
        "--skip-event-study",
        action="store_true",
        help="Skip the OFSI event-study regression branch.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the commands without executing them.",
    )
    return parser


def build_steps(args: argparse.Namespace) -> list[tuple[str, list[str]]]:
    steps: list[tuple[str, list[str]]] = []

    if args.with_network_refresh:
        steps.append(("Scrape official announcements", ["scripts/scrape_announcements.py"]))
        steps.append(("Refresh FX market data", ["scripts/fetch_fx_data.py"]))

    if not args.skip_sentiment:
        steps.append(
            (
                "Score announcement corpora with the rules-based NLP model",
                [
                    "scripts/analyze_sentiment.py",
                    "--input",
                    "data/processed/announcements.csv",
                    "data/processed/manual_consilium_announcements.csv",
                    "data/processed/uk_ofsi_designations.csv",
                ],
            )
        )

    if not args.skip_daily_signals:
        steps.append(
            (
                "Aggregate announcement scores into daily signals",
                ["scripts/build_announcement_time_series.py"],
            )
        )

    if not args.skip_fx_regressions:
        steps.append(("Run daily-signal FX regressions", ["scripts/run_fx_regressions.py"]))
        steps.append(
            (
                "Format daily-signal regression outputs",
                ["scripts/format_regression_outputs.py"],
            )
        )

    if not args.skip_event_study:
        steps.append(
            (
                "Run the OFSI event-study regressions",
                ["scripts/run_event_fx_regressions.py"],
            )
        )

    return steps


def run_step(python_executable: str, script_args: list[str], dry_run: bool) -> None:
    command = [python_executable, *script_args]
    printable = " ".join(command)
    print(printable)
    if not dry_run:
        subprocess.run(command, cwd=SANCTIONS_DIR, check=True)


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    steps = build_steps(args)
    if not steps:
        raise SystemExit("No pipeline steps selected.")

    for description, script_args in steps:
        print(f"\n==> {description}")
        run_step(args.python, script_args, args.dry_run)

    print("\nPipeline complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
