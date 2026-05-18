from __future__ import annotations

import argparse
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path

from common import TIME_SERIES_DIR, ensure_directories, load_scope_config, write_csv


def build_arg_parser() -> argparse.ArgumentParser:
    config = load_scope_config()
    study = config["study"]

    parser = argparse.ArgumentParser(
        description="Download daily FX series for sanctions-analysis targets."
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
        "--include-optional",
        action="store_true",
        help="Include optional series such as USD/RUB.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(TIME_SERIES_DIR),
        help="Directory where the FX panel files will be written.",
    )
    return parser


def compute_log_returns(rows: list[dict]) -> None:
    previous_close: float | None = None
    for row in rows:
        close_value = row.get("close")
        if close_value is None:
            row["log_return"] = None
        elif previous_close and previous_close > 0:
            row["log_return"] = round(math.log(close_value / previous_close), 8)
        else:
            row["log_return"] = None
        previous_close = close_value


def resolve_series_config(config: dict, include_optional: bool) -> list[dict]:
    required_by_plan = set(config.get("plan_fx_series", []))
    series_config: list[dict] = []

    for item in config["fx_series"]:
        if item.get("optional") and not include_optional and item["slug"] not in required_by_plan:
            continue
        series_config.append(item)

    return series_config


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    try:
        import yfinance as yf
    except ImportError as exc:
        raise SystemExit(
            "yfinance is required. Install dependencies from Sanctions/requirements.txt."
        ) from exc

    config = load_scope_config()
    series_config = resolve_series_config(config, include_optional=args.include_optional)
    ensure_directories()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    end_exclusive = (
        datetime.strptime(args.end_date, "%Y-%m-%d").date() + timedelta(days=1)
    ).isoformat()

    all_rows: list[dict] = []
    metadata: dict[str, dict] = {}

    for item in series_config:
        ticker = yf.Ticker(item["symbol"])
        history = ticker.history(
            start=args.start_date,
            end=end_exclusive,
            interval="1d",
            auto_adjust=False,
        )

        series_rows: list[dict] = []
        for timestamp, values in history.iterrows():
            row = {
                "date": timestamp.date().isoformat(),
                "series_slug": item["slug"],
                "label": item["label"],
                "vendor": "yfinance",
                "vendor_symbol": item["symbol"],
                "country": item["country"],
                "role": item["role"],
                "open": round(float(values["Open"]), 6) if values["Open"] == values["Open"] else None,
                "high": round(float(values["High"]), 6) if values["High"] == values["High"] else None,
                "low": round(float(values["Low"]), 6) if values["Low"] == values["Low"] else None,
                "close": round(float(values["Close"]), 6) if values["Close"] == values["Close"] else None,
                "adj_close": round(float(values["Close"]), 6) if values["Close"] == values["Close"] else None,
                "volume": int(values["Volume"]) if values["Volume"] == values["Volume"] else None,
            }
            series_rows.append(row)

        series_rows.sort(key=lambda row: row["date"])
        compute_log_returns(series_rows)
        all_rows.extend(series_rows)
        metadata[item["slug"]] = {
            "label": item["label"],
            "symbol": item["symbol"],
            "country": item["country"],
            "role": item["role"],
            "required_by_plan": item["slug"] in set(config.get("plan_fx_series", [])),
            "row_count": len(series_rows),
        }

    csv_path = output_dir / "fx_daily.csv"
    metadata_path = output_dir / "fx_metadata.json"

    write_csv(csv_path, all_rows)
    metadata_path.write_text(
        json.dumps(
            {
                "start_date": args.start_date,
                "end_date": args.end_date,
                "output_dir": str(output_dir),
                "series": metadata,
                "generated_at": datetime.now(UTC).replace(microsecond=0).isoformat().replace(
                    "+00:00",
                    "Z",
                ),
            },
            ensure_ascii=True,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(json.dumps({"fx_rows_written": len(all_rows), "path": str(csv_path)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
