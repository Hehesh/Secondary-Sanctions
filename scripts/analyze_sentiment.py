from __future__ import annotations

import argparse
import glob
import json
import math
import re
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

from common import (
    PROCESSED_DIR,
    SENTIMENT_SCORES_DIR,
    ensure_directories,
    normalize_whitespace,
    read_csv,
    slugify,
    write_csv,
)


ESCALATION_TERMS = {
    "sanction": 2,
    "designated": 2,
    "asset freeze": 2,
    "export control": 2,
    "price cap": 2,
    "crackdown": 2,
    "restrictive measures": 2,
    "military": 2,
    "attack": 2,
    "aggression": 2,
    "illegal invasion": 2,
    "shadow fleet": 2,
    "enforcement": 1,
    "penalty": 1,
    "condemn": 1,
}

DIPLOMACY_TERMS = {
    "diplomatic": 1,
    "dialogue": 2,
    "peace": 2,
    "ceasefire": 2,
    "support": 1,
    "humanitarian": 1,
    "aid": 1,
}

UNCERTAINTY_TERMS = (
    "may",
    "could",
    "possible",
    "risk",
    "monitor",
    "uncertain",
    "subject to",
    "if necessary",
    "contingent",
)

SANCTIONS_TERMS = (
    "sanction",
    "restrictive measures",
    "designated",
    "asset freeze",
    "circumvention",
    "evasion",
    "ofac",
    "penalty",
)

MILITARY_TERMS = (
    "military",
    "defense",
    "battlefield",
    "missile",
    "drone",
    "armed forces",
    "invasion",
    "war effort",
)

ECONOMIC_TERMS = (
    "trade",
    "finance",
    "energy",
    "oil",
    "bank",
    "payment",
    "shipping",
    "export",
    "import",
)

HUMANITARIAN_TERMS = (
    "humanitarian",
    "civilian",
    "relief",
    "refugee",
    "medical",
    "food",
    "children",
)

REQUIRED_COLUMNS = (
    "announcement_id",
    "date",
    "source_slug",
    "source_name",
    "title",
    "url",
    "full_text",
)

SENTIMENT_SCALE = 1.5
ESCALATION_SCALE = 1.75
UNCERTAINTY_SCALE = 0.75
SCORE_VERSION = "rules_density_v2"


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Score one or more announcement CSV files using normalized rules-based sentiment."
    )
    parser.add_argument(
        "--input",
        nargs="+",
        default=[str(PROCESSED_DIR / "announcements.csv")],
        help=(
            "One or more CSV files, directories, or glob patterns. "
            "Directories are expanded to their top-level *.csv files."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=str(SENTIMENT_SCORES_DIR),
        help="Directory where scored CSV files will be written.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Optional cap on the number of rows scored per input file.",
    )
    return parser


def path_has_glob(value: str) -> bool:
    return any(token in value for token in "*?[")


def resolve_input_paths(values: list[str]) -> list[Path]:
    resolved_paths: list[Path] = []
    seen: set[Path] = set()

    for value in values:
        if path_has_glob(value):
            matches = [Path(match) for match in sorted(glob.glob(value))]
        else:
            candidate = Path(value).expanduser()
            if candidate.is_dir():
                matches = sorted(candidate.glob("*.csv"))
            else:
                matches = [candidate]

        if not matches:
            raise FileNotFoundError(f"No CSV inputs matched: {value}")

        for match in matches:
            if match.is_dir():
                continue
            if match.suffix.lower() != ".csv":
                raise ValueError(f"Expected a CSV input, got: {match}")
            normalized = match.resolve()
            if normalized in seen:
                continue
            seen.add(normalized)
            resolved_paths.append(normalized)

    if not resolved_paths:
        raise ValueError("No CSV inputs were resolved.")

    return resolved_paths


def validate_rows(rows: list[dict], path: Path) -> None:
    if not rows:
        return

    missing = [column for column in REQUIRED_COLUMNS if column not in rows[0]]
    if missing:
        missing_text = ", ".join(missing)
        raise ValueError(f"{path} is missing required columns: {missing_text}")


@lru_cache(maxsize=None)
def compile_term_pattern(term: str) -> re.Pattern[str]:
    escaped = re.escape(term)
    escaped = escaped.replace(r"\ ", r"\s+")
    return re.compile(rf"(?<!\w){escaped}(?!\w)")


def count_term_occurrences(text: str, term: str) -> int:
    return len(compile_term_pattern(term).findall(text))


def weighted_hits(text: str, lexicon: dict[str, int]) -> int:
    return sum(count_term_occurrences(text, term) * weight for term, weight in lexicon.items())


def term_hits(text: str, lexicon: tuple[str, ...]) -> int:
    return sum(count_term_occurrences(text, term) for term in lexicon)


def compute_word_count(text: str) -> int:
    return max(len(text.split()), 1)


def density_per_100_words(value: float, word_count: int) -> float:
    return (value / word_count) * 100.0


def normalize_signed(value: float, scale: float) -> float:
    return round(math.tanh(value / scale), 6)


def normalize_unsigned(value: float, scale: float) -> float:
    return round(max(0.0, math.tanh(max(value, 0.0) / scale)), 6)


def score_record(record: dict) -> dict:
    text = normalize_whitespace(record["full_text"]).lower()
    word_count = compute_word_count(text)

    escalation_hits = weighted_hits(text, ESCALATION_TERMS)
    diplomacy_hits = weighted_hits(text, DIPLOMACY_TERMS)
    uncertainty_hits = term_hits(text, UNCERTAINTY_TERMS)
    sanctions_hits = term_hits(text, SANCTIONS_TERMS)
    military_hits = term_hits(text, MILITARY_TERMS)
    economic_hits = term_hits(text, ECONOMIC_TERMS)
    humanitarian_hits = term_hits(text, HUMANITARIAN_TERMS)

    escalation_density = density_per_100_words(
        escalation_hits + (0.5 * military_hits) + (0.25 * sanctions_hits),
        word_count,
    )
    diplomacy_density = density_per_100_words(
        diplomacy_hits + (0.25 * humanitarian_hits),
        word_count,
    )
    uncertainty_density = density_per_100_words(uncertainty_hits, word_count)
    sentiment_density = diplomacy_density - escalation_density

    return {
        "word_count": word_count,
        "sentiment_score": normalize_signed(sentiment_density, SENTIMENT_SCALE),
        "escalation_score": normalize_unsigned(escalation_density, ESCALATION_SCALE),
        "uncertainty_score": normalize_unsigned(uncertainty_density, UNCERTAINTY_SCALE),
        "sanctions_indicator": int(sanctions_hits > 0),
        "military_indicator": int(military_hits > 0),
        "economic_indicator": int(economic_hits > 0),
        "humanitarian_indicator": int(humanitarian_hits > 0),
        "sentiment_density_per_100_words": round(sentiment_density, 6),
        "escalation_density_per_100_words": round(escalation_density, 6),
        "diplomacy_density_per_100_words": round(diplomacy_density, 6),
        "uncertainty_density_per_100_words": round(uncertainty_density, 6),
        "escalation_term_hits": escalation_hits,
        "diplomacy_term_hits": diplomacy_hits,
        "uncertainty_term_hits": uncertainty_hits,
        "score_version": SCORE_VERSION,
    }


def build_output_path(input_path: Path, output_dir: Path, used_names: set[str]) -> Path:
    base_name = f"{input_path.stem}_sentiment_scores.csv"
    candidate_name = base_name

    if candidate_name in used_names:
        candidate_name = (
            f"{slugify(f'{input_path.parent.name}-{input_path.stem}')}_sentiment_scores.csv"
        )

    suffix = 2
    while candidate_name in used_names:
        candidate_name = f"{input_path.stem}_sentiment_scores_{suffix}.csv"
        suffix += 1

    used_names.add(candidate_name)
    return output_dir / candidate_name


def score_file(
    input_path: Path,
    output_path: Path,
    limit: int | None,
) -> dict:
    rows = read_csv(input_path)
    validate_rows(rows, input_path)
    if limit is not None:
        rows = rows[:limit]

    scored_at = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    scored_rows: list[dict] = []

    for row in rows:
        scores = score_record(row)
        output_row = {key: value for key, value in row.items() if key != "full_text"}
        output_row["input_file"] = input_path.name
        output_row["word_count"] = scores.pop("word_count")
        output_row.update(scores)
        output_row["scored_at"] = scored_at
        scored_rows.append(output_row)

    write_csv(output_path, scored_rows)

    return {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "scores_written": len(scored_rows),
    }


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    ensure_directories()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    input_paths = resolve_input_paths(args.input)
    used_output_names: set[str] = set()
    summaries: list[dict] = []
    skipped_files: list[dict] = []

    for input_path in input_paths:
        output_path = build_output_path(input_path, output_dir, used_output_names)
        try:
            summaries.append(
                score_file(input_path=input_path, output_path=output_path, limit=args.limit)
            )
        except ValueError as exc:
            skipped_files.append({"input_path": str(input_path), "reason": str(exc)})

    if not summaries:
        print(
            json.dumps(
                {
                    "processed_files": [],
                    "skipped_files": skipped_files,
                    "output_dir": str(output_dir),
                    "score_version": SCORE_VERSION,
                }
            )
        )
        return 1

    print(
        json.dumps(
            {
                "processed_files": summaries,
                "skipped_files": skipped_files,
                "output_dir": str(output_dir),
                "score_version": SCORE_VERSION,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
