from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

from common import (
    SENTIMENT_SCORES_DIR,
    TIME_SERIES_DIR,
    ensure_directories,
    load_scope_config,
    parse_iso_date,
    read_csv,
    slugify,
    write_csv,
)


DEFAULT_INPUTS = (
    SENTIMENT_SCORES_DIR / "announcements_sentiment_scores.csv",
    SENTIMENT_SCORES_DIR / "manual_consilium_announcements_sentiment_scores.csv",
)

REQUIRED_COLUMNS = (
    "announcement_id",
    "date",
    "word_count",
    "sentiment_score",
    "escalation_score",
    "uncertainty_score",
)


def build_arg_parser() -> argparse.ArgumentParser:
    config = load_scope_config()
    study = config["study"]

    parser = argparse.ArgumentParser(
        description="Aggregate scored announcement corpora into a daily time series."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        default=[str(path) for path in DEFAULT_INPUTS],
        help="Scored announcement CSV files to aggregate.",
    )
    parser.add_argument(
        "--start-date",
        default=study["analysis_start"],
        help="Inclusive YYYY-MM-DD lower bound for the daily index.",
    )
    parser.add_argument(
        "--end-date",
        default=study["analysis_end"],
        help="Inclusive YYYY-MM-DD upper bound for the daily index.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(TIME_SERIES_DIR),
        help="Directory where the daily time-series files will be written.",
    )
    return parser


def corpus_slug(path: Path) -> str:
    stem = path.stem
    if stem.endswith("_sentiment_scores"):
        stem = stem[: -len("_sentiment_scores")]
    return slugify(stem).replace("-", "_")


def validate_rows(rows: list[dict], path: Path) -> None:
    if not rows:
        return

    missing = [column for column in REQUIRED_COLUMNS if column not in rows[0]]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"{path} is missing required columns: {missing_text}")


def parse_int(value: str | int | None) -> int:
    if value in (None, ""):
        return 0
    return int(float(value))


def parse_float(value: str | float | None) -> float:
    if value in (None, ""):
        return 0.0
    return float(value)


def empty_accumulator() -> dict:
    return {
        "announcement_count": 0,
        "total_word_count": 0,
        "sum_sentiment": 0.0,
        "sum_escalation": 0.0,
        "sum_uncertainty": 0.0,
        "max_escalation": None,
    }


def update_accumulator(accumulator: dict, row: dict) -> None:
    accumulator["announcement_count"] += 1
    accumulator["total_word_count"] += row["word_count"]
    accumulator["sum_sentiment"] += row["sentiment_score"]
    accumulator["sum_escalation"] += row["escalation_score"]
    accumulator["sum_uncertainty"] += row["uncertainty_score"]

    max_escalation = accumulator["max_escalation"]
    if max_escalation is None or row["escalation_score"] > max_escalation:
        accumulator["max_escalation"] = row["escalation_score"]


def finalize_accumulator(accumulator: dict | None) -> dict:
    if not accumulator or accumulator["announcement_count"] == 0:
        return {
            "announcement_count": 0,
            "total_word_count": 0,
            "attention_proxy": 0.0,
            "avg_sentiment": None,
            "avg_escalation": None,
            "avg_uncertainty": None,
            "max_escalation": None,
        }

    count = accumulator["announcement_count"]
    total_word_count = accumulator["total_word_count"]
    return {
        "announcement_count": count,
        "total_word_count": total_word_count,
        "attention_proxy": round(count + (total_word_count / 1000.0), 6),
        "avg_sentiment": round(accumulator["sum_sentiment"] / count, 6),
        "avg_escalation": round(accumulator["sum_escalation"] / count, 6),
        "avg_uncertainty": round(accumulator["sum_uncertainty"] / count, 6),
        "max_escalation": round(float(accumulator["max_escalation"]), 6),
    }


def iter_dates(start_date: date, end_date: date) -> list[str]:
    values: list[str] = []
    current = start_date
    while current <= end_date:
        values.append(current.isoformat())
        current += timedelta(days=1)
    return values


def load_corpus_rows(
    path: Path,
    start_date: date,
    end_date: date,
) -> tuple[str, list[dict], dict]:
    rows = read_csv(path)
    validate_rows(rows, path)

    slug = corpus_slug(path)
    deduped_rows: list[dict] = []
    seen_ids: set[str] = set()
    skipped_duplicates = 0
    skipped_outside_window = 0

    for raw_row in rows:
        announcement_id = raw_row["announcement_id"]
        if announcement_id in seen_ids:
            skipped_duplicates += 1
            continue

        row_date = parse_iso_date(raw_row["date"])
        if row_date < start_date or row_date > end_date:
            skipped_outside_window += 1
            continue

        seen_ids.add(announcement_id)
        deduped_rows.append(
            {
                "announcement_id": announcement_id,
                "date": row_date.isoformat(),
                "word_count": parse_int(raw_row["word_count"]),
                "sentiment_score": parse_float(raw_row["sentiment_score"]),
                "escalation_score": parse_float(raw_row["escalation_score"]),
                "uncertainty_score": parse_float(raw_row["uncertainty_score"]),
            }
        )

    return (
        slug,
        deduped_rows,
        {
            "input_path": str(path),
            "corpus_slug": slug,
            "rows_read": len(rows),
            "rows_used": len(deduped_rows),
            "duplicate_rows_removed": skipped_duplicates,
            "rows_outside_window": skipped_outside_window,
        },
    )


def build_daily_rows(
    corpus_slugs: list[str],
    corpus_daily: dict[str, dict[str, dict]],
    combined_daily: dict[str, dict],
    daily_index: list[str],
) -> list[dict]:
    output_rows: list[dict] = []

    for day in daily_index:
        row = {"date": day}

        combined_metrics = finalize_accumulator(combined_daily.get(day))
        for key, value in combined_metrics.items():
            row[f"all_sources_{key}"] = value

        for slug in corpus_slugs:
            metrics = finalize_accumulator(corpus_daily[slug].get(day))
            for key, value in metrics.items():
                row[f"{slug}_{key}"] = value

        row["active_corpus_count"] = sum(
            1 for slug in corpus_slugs if row[f"{slug}_announcement_count"] > 0
        )
        output_rows.append(row)

    return output_rows


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    start_date = parse_iso_date(args.start_date)
    end_date = parse_iso_date(args.end_date)
    if end_date < start_date:
        raise SystemExit("--end-date must be on or after --start-date.")

    ensure_directories()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    corpus_daily: dict[str, dict[str, dict]] = defaultdict(dict)
    combined_daily: dict[str, dict] = {}
    corpus_slugs: list[str] = []
    seen_combined_ids: set[str] = set()
    cross_corpus_duplicates = 0
    input_summaries: list[dict] = []

    for input_value in args.input:
        input_path = Path(input_value).expanduser().resolve()
        slug, rows, summary = load_corpus_rows(input_path, start_date, end_date)
        corpus_slugs.append(slug)
        input_summaries.append(summary)

        for row in rows:
            daily_accumulator = corpus_daily[slug].setdefault(
                row["date"],
                empty_accumulator(),
            )
            update_accumulator(daily_accumulator, row)

            if row["announcement_id"] in seen_combined_ids:
                cross_corpus_duplicates += 1
                continue

            seen_combined_ids.add(row["announcement_id"])
            combined_accumulator = combined_daily.setdefault(
                row["date"],
                empty_accumulator(),
            )
            update_accumulator(combined_accumulator, row)

    daily_rows = build_daily_rows(
        corpus_slugs=corpus_slugs,
        corpus_daily=corpus_daily,
        combined_daily=combined_daily,
        daily_index=iter_dates(start_date, end_date),
    )

    csv_path = output_dir / "announcement_daily_signals.csv"
    metadata_path = output_dir / "announcement_daily_signals_metadata.json"
    write_csv(csv_path, daily_rows)

    metadata_path.write_text(
        json.dumps(
            {
                "start_date": args.start_date,
                "end_date": args.end_date,
                "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat().replace(
                    "+00:00",
                    "Z",
                ),
                "attention_proxy_formula": (
                    "daily attention proxy = announcement_count + (total_word_count / 1000)"
                ),
                "input_summaries": input_summaries,
                "cross_corpus_duplicates_skipped_in_all_sources": cross_corpus_duplicates,
                "output_path": str(csv_path),
            },
            ensure_ascii=True,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "rows_written": len(daily_rows),
                "output_path": str(csv_path),
                "metadata_path": str(metadata_path),
                "corpora": corpus_slugs,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
