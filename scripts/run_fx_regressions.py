from __future__ import annotations

import argparse
import warnings
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ValueWarning

from common import TIME_SERIES_DIR, ensure_directories


DEFAULT_SANCTIONS_PATH = TIME_SERIES_DIR / "announcement_daily_signals.csv"
DEFAULT_FX_PATH = TIME_SERIES_DIR / "fx_daily.csv"
DEFAULT_PANEL_PATH = TIME_SERIES_DIR / "fx_regression_panel.csv"
DEFAULT_COEFFICIENTS_PATH = TIME_SERIES_DIR / "fx_regression_coefficients.csv"
DEFAULT_SUMMARIES_PATH = TIME_SERIES_DIR / "fx_regression_summaries.txt"
DEFAULT_HAC_LAGS = 3

BASE_SIGNAL_COLUMNS = {
    "all_sources_announcement_count": "announcement_count",
    "all_sources_attention_proxy": "attention_proxy",
    "all_sources_avg_sentiment": "sentiment_score",
    "all_sources_avg_escalation": "escalation_score",
    "all_sources_avg_uncertainty": "uncertainty_score",
    "all_sources_max_escalation": "max_escalation",
}

MODEL_SPECS = (
    {
        "model_name": "model_1",
        "title": "Model 1: Next-Day Returns on Daily Sanctions Signals",
        "y_var": "return_t1",
        "x_vars": [
            "escalation_score",
            "uncertainty_score",
            "sanctions_event",
            "sanctions_lag1",
        ],
    },
    {
        "model_name": "model_3",
        "title": "Model 3: Three-Day Returns on Daily Sanctions Signals",
        "y_var": "return_t3",
        "x_vars": [
            "escalation_score",
            "uncertainty_score",
            "sanctions_event",
            "sanctions_lag1",
        ],
    },
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run HAC-robust OLS regressions of FX returns on sanctions signals."
    )
    parser.add_argument(
        "--sanctions-path",
        default=str(DEFAULT_SANCTIONS_PATH),
        help="Path to announcement_daily_signals.csv.",
    )
    parser.add_argument(
        "--fx-path",
        default=str(DEFAULT_FX_PATH),
        help="Path to fx_daily.csv.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(TIME_SERIES_DIR),
        help="Directory where regression outputs will be written.",
    )
    parser.add_argument(
        "--currency",
        nargs="*",
        default=None,
        help="Optional subset of currency labels to estimate.",
    )
    return parser


def prepare_data(sanctions_df: pd.DataFrame, fx_df: pd.DataFrame) -> pd.DataFrame:
    sanctions = sanctions_df.copy()
    fx = fx_df.copy()

    sanctions["date"] = pd.to_datetime(sanctions["date"])
    sanctions = sanctions.rename(columns=BASE_SIGNAL_COLUMNS)

    numeric_signal_columns = [
        "announcement_count",
        "attention_proxy",
        "sentiment_score",
        "escalation_score",
        "uncertainty_score",
        "max_escalation",
    ]
    for column in numeric_signal_columns:
        sanctions[column] = pd.to_numeric(sanctions[column], errors="coerce")

    sanctions["announcement_count"] = sanctions["announcement_count"].fillna(0)
    sanctions["attention_proxy"] = sanctions["attention_proxy"].fillna(0)
    sanctions["sentiment_score"] = sanctions["sentiment_score"].fillna(0)
    sanctions["escalation_score"] = sanctions["escalation_score"].fillna(0)
    sanctions["uncertainty_score"] = sanctions["uncertainty_score"].fillna(0)
    sanctions["max_escalation"] = sanctions["max_escalation"].fillna(0)

    sanctions = sanctions.sort_values("date").reset_index(drop=True)
    sanctions["sanctions_announcement"] = (sanctions["announcement_count"] > 0).astype(int)
    sanctions["sanctions_event"] = sanctions["sanctions_announcement"]
    sanctions["sanctions_lag1"] = sanctions["sanctions_event"].shift(1).fillna(0).astype(int)
    sanctions["sentiment_lag1"] = sanctions["sentiment_score"].shift(1).fillna(0)
    sanctions["sentiment_lag2"] = sanctions["sentiment_score"].shift(2).fillna(0)

    fx["date"] = pd.to_datetime(fx["date"])
    fx["log_return"] = pd.to_numeric(fx["log_return"], errors="coerce")
    fx = fx.sort_values(["label", "date"]).reset_index(drop=True)

    grouped_returns = fx.groupby("label")["log_return"]
    fx["return_t1"] = grouped_returns.shift(-1)
    fx["return_t3"] = (
        grouped_returns.shift(-1)
        + grouped_returns.shift(-2)
        + grouped_returns.shift(-3)
    )

    merged = fx.merge(
        sanctions[
            [
                "date",
                "announcement_count",
                "attention_proxy",
                "sentiment_score",
                "escalation_score",
                "uncertainty_score",
                "max_escalation",
                "sanctions_announcement",
                "sanctions_event",
                "sanctions_lag1",
                "sentiment_lag1",
                "sentiment_lag2",
            ]
        ],
        on="date",
        how="left",
        validate="many_to_one",
    )

    fill_zero_columns = [
        "announcement_count",
        "attention_proxy",
        "sentiment_score",
        "escalation_score",
        "uncertainty_score",
        "max_escalation",
        "sanctions_announcement",
        "sanctions_event",
        "sanctions_lag1",
        "sentiment_lag1",
        "sentiment_lag2",
    ]
    for column in fill_zero_columns:
        merged[column] = merged[column].fillna(0)

    merged["sanctions_announcement"] = merged["sanctions_announcement"].astype(int)
    merged["sanctions_event"] = merged["sanctions_event"].astype(int)
    merged["sanctions_lag1"] = merged["sanctions_lag1"].astype(int)

    return merged


def run_regression(
    panel_df: pd.DataFrame,
    y_var: str,
    x_vars: list[str],
    currency_label: str | None = None,
    model_name: str | None = None,
    hac_lags: int = DEFAULT_HAC_LAGS,
) -> dict:
    data = panel_df.copy()
    if currency_label is not None:
        data = data.loc[data["label"] == currency_label].copy()

    regression_columns = ["date", "label", y_var, *x_vars]
    regression_data = data.loc[:, regression_columns].dropna().copy()
    if regression_data.empty:
        raise ValueError(
            f"No observations available for {currency_label or 'all currencies'} and {y_var}."
        )

    y = regression_data[y_var]
    x = sm.add_constant(regression_data[x_vars], has_constant="add")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ValueWarning)
        result = sm.OLS(y, x).fit(cov_type="HAC", cov_kwds={"maxlags": hac_lags})

    confidence_intervals = result.conf_int()
    coefficient_rows: list[dict] = []
    for term in result.params.index:
        coefficient_rows.append(
            {
                "currency_label": currency_label,
                "model_name": model_name,
                "dependent_variable": y_var,
                "term": term,
                "coefficient": result.params[term],
                "std_error_hac": result.bse[term],
                "t_stat": result.tvalues[term],
                "p_value": result.pvalues[term],
                "conf_int_low": confidence_intervals.loc[term, 0],
                "conf_int_high": confidence_intervals.loc[term, 1],
                "nobs": int(result.nobs),
                "rsquared": result.rsquared,
                "rsquared_adj": result.rsquared_adj,
                "hac_lags": hac_lags,
            }
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ValueWarning)
        summary_text = result.summary().as_text()

    return {
        "result": result,
        "summary_text": summary_text,
        "coefficients": pd.DataFrame(coefficient_rows),
        "regression_data": regression_data,
    }


def run_all_models(
    sanctions_df: pd.DataFrame,
    fx_df: pd.DataFrame,
    currency_list: list[str],
) -> tuple[pd.DataFrame, pd.DataFrame, str]:
    panel = prepare_data(sanctions_df, fx_df)

    coefficient_frames: list[pd.DataFrame] = []
    summary_blocks: list[str] = []

    for currency_label in currency_list:
        currency_panel = panel.loc[panel["label"] == currency_label].copy()
        summary_blocks.append("=" * 100)
        summary_blocks.append(f"Currency: {currency_label}")
        summary_blocks.append(f"Panel rows before regression filtering: {len(currency_panel)}")

        for spec in MODEL_SPECS:
            regression_output = run_regression(
                panel_df=currency_panel,
                y_var=spec["y_var"],
                x_vars=spec["x_vars"],
                currency_label=currency_label,
                model_name=spec["model_name"],
                hac_lags=DEFAULT_HAC_LAGS,
            )

            coefficient_frames.append(regression_output["coefficients"])
            summary_blocks.append("-" * 100)
            summary_blocks.append(
                f"{spec['title']} | dependent variable: {spec['y_var']} | "
                f"regressors: {', '.join(spec['x_vars'])}"
            )
            summary_blocks.append(regression_output["summary_text"])

    coefficients_df = pd.concat(coefficient_frames, ignore_index=True)
    summary_text = "\n".join(summary_blocks)
    return panel, coefficients_df, summary_text


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    ensure_directories()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    sanctions_df = pd.read_csv(args.sanctions_path)
    fx_df = pd.read_csv(args.fx_path)

    available_currencies = sorted(fx_df["label"].dropna().unique().tolist())
    if args.currency:
        missing = sorted(set(args.currency) - set(available_currencies))
        if missing:
            missing_text = ", ".join(missing)
            raise SystemExit(f"Unknown currency labels requested: {missing_text}")
        currency_list = args.currency
    else:
        currency_list = available_currencies

    panel_df, coefficients_df, summary_text = run_all_models(
        sanctions_df=sanctions_df,
        fx_df=fx_df,
        currency_list=currency_list,
    )

    panel_path = output_dir / DEFAULT_PANEL_PATH.name
    coefficients_path = output_dir / DEFAULT_COEFFICIENTS_PATH.name
    summaries_path = output_dir / DEFAULT_SUMMARIES_PATH.name

    panel_to_write = panel_df.copy()
    panel_to_write["date"] = panel_to_write["date"].dt.date.astype(str)
    panel_to_write.to_csv(panel_path, index=False)
    coefficients_df.to_csv(coefficients_path, index=False)
    summaries_path.write_text(summary_text, encoding="utf-8")

    print(summary_text)
    print()
    print(f"Prepared panel written to: {panel_path}")
    print(f"Coefficient table written to: {coefficients_path}")
    print(f"Regression summaries written to: {summaries_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
