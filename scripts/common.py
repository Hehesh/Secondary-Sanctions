from __future__ import annotations

import csv
import hashlib
import json
import re
import sys
from datetime import date, datetime
from pathlib import Path
from typing import Iterable, Sequence


SANCTIONS_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = SANCTIONS_DIR / "data"
CONFIG_PATH = SANCTIONS_DIR / "config" / "project_scope.json"
RAW_ANNOUNCEMENTS_DIR = DATA_DIR / "raw" / "announcements"
PROCESSED_DIR = DATA_DIR / "processed"
TIME_SERIES_DIR = DATA_DIR / "time_series"
SENTIMENT_SCORES_DIR = SANCTIONS_DIR / "sentiment_scores"


def load_scope_config() -> dict:
    return json.loads(CONFIG_PATH.read_text(encoding="utf-8"))


def ensure_directories() -> None:
    RAW_ANNOUNCEMENTS_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    TIME_SERIES_DIR.mkdir(parents=True, exist_ok=True)
    SENTIMENT_SCORES_DIR.mkdir(parents=True, exist_ok=True)


def parse_iso_date(value: str) -> date:
    return datetime.strptime(value, "%Y-%m-%d").date()


def normalize_whitespace(value: str) -> str:
    return re.sub(r"\s+", " ", value or "").strip()


def slugify(value: str) -> str:
    value = normalize_whitespace(value).lower()
    value = re.sub(r"[^a-z0-9]+", "-", value)
    return value.strip("-")


def announcement_id(source_slug: str, announcement_date: str, title: str) -> str:
    payload = f"{source_slug}|{announcement_date}|{normalize_whitespace(title)}"
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:10]
    return f"{source_slug}-{announcement_date}-{digest}"


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=True))
            handle.write("\n")


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def read_csv(path: Path) -> list[dict]:
    csv.field_size_limit(sys.maxsize)
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        return [dict(row) for row in reader]


def write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        path.write_text("", encoding="utf-8")
        return

    fieldnames: list[str] = []
    seen: set[str] = set()
    for row in rows:
        for key in row.keys():
            if key not in seen:
                seen.add(key)
                fieldnames.append(key)

    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def save_raw_announcement(record: dict) -> Path:
    source_slug = record["source_slug"]
    target_dir = RAW_ANNOUNCEMENTS_DIR / source_slug
    target_dir.mkdir(parents=True, exist_ok=True)
    path = target_dir / f"{record['announcement_id']}.json"
    path.write_text(json.dumps(record, ensure_ascii=True, indent=2), encoding="utf-8")
    return path


def sentence_split(text: str) -> list[str]:
    text = normalize_whitespace(text)
    if not text:
        return []
    return [
        segment.strip()
        for segment in re.split(r"(?<=[.!?])\s+", text)
        if segment.strip()
    ]


def iso_week_key(value: str) -> str:
    day = parse_iso_date(value)
    iso_year, iso_week, _ = day.isocalendar()
    return f"{iso_year}-W{iso_week:02d}"


def within_window(value: str, start_date: str, end_date: str) -> bool:
    day = parse_iso_date(value)
    return parse_iso_date(start_date) <= day <= parse_iso_date(end_date)
