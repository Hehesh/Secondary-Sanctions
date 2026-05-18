# Sanctions

## Overview

This project studies whether official sanctions-related government communication during the Russia-Ukraine war aligns with foreign exchange market moves. It converts announcement text into daily sentiment, escalation, and uncertainty signals, then links those signals to FX returns through simple HAC-robust regressions and an OFSI-focused event-study branch.

The project was also submitted for an International Finance course, so the empirical framing is intentionally centered on exchange rates, sanctions shocks, and market-facing interpretation rather than on pure NLP benchmarking.

## Repository Structure

- `scripts/scrape_announcements.py`: collects official announcements from Treasury, Consilium, and GOV.UK
- `scripts/analyze_sentiment.py`: scores announcement text with a rules-based NLP pipeline
- `scripts/build_announcement_time_series.py`: aggregates announcement-level scores into daily signals
- `scripts/run_fx_regressions.py`: estimates daily-signal FX regressions
- `scripts/format_regression_outputs.py`: turns regression coefficients into tables and charts
- `scripts/run_event_fx_regressions.py`: estimates the OFSI event-study regressions
- `scripts/run_pipeline.py`: readable entry point that runs the main workflow in sequence
- `data/processed/`: cleaned announcement corpora
- `sentiment_scores/`: scored announcement corpora
- `data/time_series/`: daily signals, FX panel data, regression outputs, and charts

## Research Design

- Topic: sanctions communication during the Russia-Ukraine war
- Main analysis window: `2024-01-01` through `2025-12-31`
- Text features: sentiment, escalation, uncertainty, attention proxy, and announcement counts
- Market data: daily FX series for secondary-sanctions targets and control currencies

## Pipeline

1. Collect or refresh announcement data from official government sources.
2. Score each corpus with the rules-based sentiment pipeline.
3. Aggregate scored announcements into daily signals.
4. Merge those signals with FX returns and estimate daily-signal regressions.
5. Run a narrower OFSI designation event-study as a complementary specification.

The main rebuild command is:

```bash
python scripts/run_pipeline.py
```

To also refresh scraped announcements and FX data before rebuilding outputs:

```bash
python scripts/run_pipeline.py --with-network-refresh
```

## Outputs

Rebuilding the full analysis writes outputs to `data/time_series/`, including:

- `announcement_daily_signals.csv`
- `fx_daily.csv`
- `fx_regression_panel.csv`
- `fx_regression_coefficients.csv`
- `fx_regression_summaries.txt`
- `event_fx_regression_panel.csv`
- `event_fx_regression_coefficients.csv`
- `event_fx_regression_summaries.txt`
- regression tables and charts for the retained non-collinear specifications

## Method Notes

- The rules-based scoring system normalizes term-density measures rather than training a predictive model.
- The retained regression specifications intentionally exclude older interaction models that were perfectly co-linear with their base regressors in this dataset.
- The project is best read as a structured empirical portfolio piece and course research project, not as a causal trading system.

## Setup

```bash
pip install -r requirements.txt
```

## Limitations

- The design is associational, not causal.
- Government announcements are only one source of wartime information reaching FX markets.
- Sample sizes remain modest once the study is narrowed to sanctions-relevant announcements and a fixed window.
- The current regressions do not yet control for broader macroeconomic drivers that may move currencies on the same days.

## Future Directions

- Add macroeconomic controls such as trade flow, commodity exposure, interest-rate differentials, and broader risk proxies to future regressions.
- Compare sanctions communication across governments with harmonized source coverage.
- Extend the event-study branch with alternative windows and robustness checks once more identified event definitions are available.
