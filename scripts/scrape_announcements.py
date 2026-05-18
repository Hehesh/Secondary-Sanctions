from __future__ import annotations

import argparse
import json
import re
import sys
import time
from datetime import UTC, datetime
from typing import Iterable
from urllib.parse import urljoin, urlparse

import requests
from bs4 import BeautifulSoup

from common import (
    PROCESSED_DIR,
    announcement_id,
    ensure_directories,
    iso_week_key,
    load_scope_config,
    normalize_whitespace,
    save_raw_announcement,
    within_window,
    write_csv,
    write_jsonl,
)


DATE_PATTERNS = (
    "%Y-%m-%d",
    "%Y-%m-%dT%H:%M:%S",
    "%Y-%m-%dT%H:%M:%S%z",
    "%B %d, %Y",
    "%b %d, %Y",
    "%d %B %Y",
    "%d %b %Y",
)

MAIN_CONTENT_SELECTORS = (
    "main",
    "article",
    "[role='main']",
    ".gem-c-govspeak",
    ".field--name-body",
    ".news-article",
    ".press-release",
    ".wysiwyg",
    ".region-content",
)


def build_arg_parser() -> argparse.ArgumentParser:
    config = load_scope_config()
    study = config["study"]

    parser = argparse.ArgumentParser(
        description="Scrape official Russia-Ukraine sanctions announcements."
    )
    parser.add_argument(
        "--start-date",
        default=study["analysis_start"],
        help="Inclusive YYYY-MM-DD lower bound.",
    )
    parser.add_argument(
        "--end-date",
        default=study["analysis_end"],
        help="Inclusive YYYY-MM-DD upper bound.",
    )
    parser.add_argument(
        "--max-pages",
        type=int,
        default=study.get("default_max_pages", 30),
        help="Maximum listing pages to scan per source.",
    )
    parser.add_argument(
        "--max-per-week",
        type=int,
        default=study["target_announcements_per_week_max"],
        help="Maximum kept announcements per ISO week across all sources.",
    )
    parser.add_argument(
        "--sources",
        nargs="*",
        default=[source["slug"] for source in config["sources"]],
        help="Optional subset of source slugs.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="HTTP timeout in seconds.",
    )
    parser.add_argument(
        "--sleep-seconds",
        type=float,
        default=0.5,
        help="Delay between article fetches.",
    )
    return parser


def parse_date(raw_value: str | None) -> str | None:
    if not raw_value:
        return None

    candidate = normalize_whitespace(raw_value.replace("|", " "))
    candidate = candidate.split("Published", 1)[-1].strip()
    candidate = candidate.split("Updated", 1)[0].strip()
    candidate = candidate[:40]

    if "T" in candidate and candidate.endswith("Z"):
        candidate = candidate.replace("Z", "+00:00")

    for pattern in DATE_PATTERNS:
        try:
            return datetime.strptime(candidate, pattern).date().isoformat()
        except ValueError:
            continue

    match = re.search(
        r"(\d{4}-\d{2}-\d{2}|[A-Z][a-z]+ \d{1,2}, \d{4}|\d{1,2} [A-Z][a-z]+ \d{4})",
        candidate,
    )
    if match:
        return parse_date(match.group(1))

    return None


def request_html(session: requests.Session, url: str, timeout: int) -> str:
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    return response.text


def looks_relevant(text: str, keywords: Iterable[str]) -> bool:
    lowered = text.lower()
    return any(keyword.lower() in lowered for keyword in keywords)


def dedupe_listing_links(
    anchors: Iterable,
    base_url: str,
    allowed_prefixes: list[str],
) -> list[tuple[str, str]]:
    items: list[tuple[str, str]] = []
    seen: set[str] = set()

    for anchor in anchors:
        href = anchor.get("href")
        title = normalize_whitespace(anchor.get_text(" ", strip=True))
        if not href or not title:
            continue
        url = urljoin(base_url, href)
        path = urlparse(url).path
        if not any(path.startswith(prefix) for prefix in allowed_prefixes):
            continue
        if url in seen:
            continue
        seen.add(url)
        items.append((title, url))

    return items


def iter_listing_urls(source: dict, max_pages: int) -> Iterable[tuple[str, str]]:
    queries = source.get("listing_queries")
    if queries:
        for query in queries:
            label = query.get("label", "default")
            for page in range(max_pages):
                url = (
                    query["first_page"]
                    if page == 0
                    else query["template"].format(page=page)
                )
                yield label, url
        return

    # Backward-compatible fallback for older configs.
    for page in range(max_pages):
        url = (
            source["listing_url_first_page"]
            if page == 0
            else source["listing_url_template"].format(page=page)
        )
        yield "default", url


def extract_listing_entries(source: dict, html: str) -> list[dict]:
    soup = BeautifulSoup(html, "html.parser")
    anchors = dedupe_listing_links(
        soup.find_all("a"),
        base_url=source["base_url"],
        allowed_prefixes=source["allowed_path_prefixes"],
    )

    entries: list[dict] = []
    for title, url in anchors:
        parent_text = normalize_whitespace(
            anchor_context_text(soup, url, source["base_url"])
        )
        listing_date = parse_date(parent_text)
        entries.append(
            {
                "title": title,
                "url": url,
                "listing_date": listing_date,
            }
        )
    return entries


def anchor_context_text(soup: BeautifulSoup, url: str, base_url: str) -> str:
    for anchor in soup.find_all("a"):
        href = anchor.get("href")
        if not href:
            continue
        if urljoin(base_url, href) == url:
            return anchor.parent.get_text(" ", strip=True)
    return ""


def extract_title(soup: BeautifulSoup) -> str | None:
    for selector in ("h1", "meta[property='og:title']", "title"):
        node = soup.select_one(selector)
        if not node:
            continue
        if node.name == "meta":
            value = node.get("content")
        else:
            value = node.get_text(" ", strip=True)
        if value:
            return normalize_whitespace(value)
    return None


def extract_article_date(soup: BeautifulSoup) -> str | None:
    for time_node in soup.find_all("time"):
        parsed = parse_date(time_node.get("datetime") or time_node.get_text(" ", strip=True))
        if parsed:
            return parsed

    page_text = soup.get_text(" ", strip=True)
    return parse_date(page_text)


def extract_main_text(soup: BeautifulSoup) -> str:
    for selector in MAIN_CONTENT_SELECTORS:
        node = soup.select_one(selector)
        if not node:
            continue
        for tag in node.select("script, style, nav, header, footer, form"):
            tag.decompose()
        text = normalize_whitespace(node.get_text(" ", strip=True))
        if len(text.split()) >= 80:
            return text

    fallback = normalize_whitespace(soup.get_text(" ", strip=True))
    return fallback


def fetch_article_record(
    session: requests.Session,
    source: dict,
    listing_entry: dict,
    args: argparse.Namespace,
    keywords: list[str],
) -> dict | None:
    title_hint = listing_entry["title"]
    url = listing_entry["url"]

    article_html = request_html(session, url, timeout=args.timeout)
    soup = BeautifulSoup(article_html, "html.parser")

    title = extract_title(soup) or title_hint
    announcement_date = extract_article_date(soup) or listing_entry["listing_date"]
    if not announcement_date:
        return None

    if not within_window(announcement_date, args.start_date, args.end_date):
        return None

    text = extract_main_text(soup)
    if not looks_relevant(f"{title}\n{text}", keywords):
        return None

    ann_id = announcement_id(source["slug"], announcement_date, title)
    scraped_at = datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    week_key = iso_week_key(announcement_date)

    record = {
        "announcement_id": ann_id,
        "date": announcement_date,
        "week_key": week_key,
        "source_slug": source["slug"],
        "source_name": source["name"],
        "title": title,
        "url": url,
        "full_text": text,
        "word_count": len(text.split()),
        "scraped_at": scraped_at,
    }
    save_raw_announcement(
        {
            **record,
            "raw_html_length": len(article_html),
        }
    )
    return record


def scrape_source(
    session: requests.Session,
    source: dict,
    args: argparse.Namespace,
    keywords: list[str],
) -> tuple[list[dict], dict]:
    collected: list[dict] = []
    seen_urls: set[str] = set()
    stats = {
        "listing_pages_scanned": 0,
        "listing_pages_failed": 0,
        "candidate_links_seen": 0,
        "articles_fetched": 0,
        "articles_kept": 0,
        "article_failures": 0,
    }

    for _, listing_url in iter_listing_urls(source, args.max_pages):
        stats["listing_pages_scanned"] += 1

        try:
            listing_html = request_html(session, listing_url, timeout=args.timeout)
        except requests.RequestException as exc:
            stats["listing_pages_failed"] += 1
            print(f"[warn] failed listing page {listing_url}: {exc}", file=sys.stderr)
            continue

        for entry in extract_listing_entries(source, listing_html):
            stats["candidate_links_seen"] += 1
            if entry["url"] in seen_urls:
                continue
            seen_urls.add(entry["url"])

            try:
                stats["articles_fetched"] += 1
                record = fetch_article_record(
                    session=session,
                    source=source,
                    listing_entry=entry,
                    args=args,
                    keywords=keywords,
                )
            except requests.RequestException as exc:
                stats["article_failures"] += 1
                print(f"[warn] failed article {entry['url']}: {exc}", file=sys.stderr)
                continue

            if record:
                collected.append(record)
                stats["articles_kept"] += 1
                time.sleep(args.sleep_seconds)

    return collected, stats


def weekly_cap_filter(records: list[dict], max_per_week: int) -> list[dict]:
    if max_per_week <= 0:
        return sorted(records, key=lambda item: (item["date"], item["announcement_id"]))

    counts: dict[str, int] = {}
    kept: list[dict] = []

    for record in sorted(records, key=lambda item: (item["date"], item["announcement_id"]), reverse=True):
        week_key = record["week_key"]
        count = counts.get(week_key, 0)
        if count >= max_per_week:
            continue
        counts[week_key] = count + 1
        kept.append(record)

    return sorted(kept, key=lambda item: (item["date"], item["announcement_id"]))


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    ensure_directories()
    config = load_scope_config()
    keywords = config["keyword_filters"]
    selected_sources = [
        source for source in config["sources"] if source["slug"] in set(args.sources)
    ]

    if not selected_sources:
        parser.error("No valid sources selected.")

    session = requests.Session()
    session.headers.update(
        {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/124.0.0.0 Safari/537.36 sanctions-research-bot/0.1"
            ),
            "Accept-Language": "en-US,en;q=0.9",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Referer": "https://www.google.com/",
        }
    )

    all_records: list[dict] = []
    source_stats: dict[str, dict] = {}
    for source in selected_sources:
        records, stats = scrape_source(session, source, args, keywords)
        all_records.extend(records)
        source_stats[source["slug"]] = stats

    deduped: dict[str, dict] = {record["announcement_id"]: record for record in all_records}
    records = weekly_cap_filter(list(deduped.values()), args.max_per_week)

    jsonl_path = PROCESSED_DIR / "announcements.jsonl"
    csv_path = PROCESSED_DIR / "announcements.csv"
    manifest_path = PROCESSED_DIR / "scrape_manifest.json"

    write_jsonl(jsonl_path, records)
    write_csv(csv_path, records)
    manifest_path.write_text(
        json.dumps(
            {
                "record_count": len(records),
                "start_date": args.start_date,
                "end_date": args.end_date,
                "max_pages": args.max_pages,
                "max_per_week": args.max_per_week,
                "sources": [source["slug"] for source in selected_sources],
                "source_stats": source_stats,
                "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            },
            ensure_ascii=True,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(
        json.dumps(
            {
                "announcements_written": len(records),
                "path": str(jsonl_path),
                "source_stats": source_stats,
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
