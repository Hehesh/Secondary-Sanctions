from __future__ import annotations

import argparse
import json
import os
import tempfile
import warnings
from pathlib import Path

import pandas as pd
import statsmodels.api as sm
from statsmodels.tools.sm_exceptions import ValueWarning

from common import SENTIMENT_SCORES_DIR, TIME_SERIES_DIR, ensure_directories


CACHE_DIR = Path(tempfile.gettempdir()) / "sanctions-cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("XDG_CACHE_HOME", str(CACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(CACHE_DIR / "matplotlib"))


DEFAULT_OFSI_SCORES_PATH = SENTIMENT_SCORES_DIR / "uk_ofsi_designations_sentiment_scores.csv"
DEFAULT_FX_PATH = TIME_SERIES_DIR / "fx_daily.csv"
DEFAULT_OUTPUT_DIR = TIME_SERIES_DIR

DEFAULT_CURRENCIES = ["USD/RUB", "EUR/USD", "USD/ILS"]

PANEL_FILENAME = "event_fx_regression_panel.csv"
COEFFICIENTS_FILENAME = "event_fx_regression_coefficients.csv"
SUMMARIES_FILENAME = "event_fx_regression_summaries.txt"
METADATA_FILENAME = "event_fx_regression_metadata.json"

MODEL_SPECS = (
    {
        "model_name": "model_1",
        "title": "Model 1: Next-Day Returns on High Escalation Days",
        "y_var": "return_t1",
        "x_vars": ["high_escalation_day"],
    },
)

MODEL_TERM_ORDER = {
    "model_1": ["const", "high_escalation_day"],
}

TERM_LABELS = {
    "const": "Intercept",
    "high_escalation_day": "High Escalation Day",
}

TABLE_OUTPUTS = {
    "model_1_csv": "event_model_1_regression_table.csv",
    "model_1_png": "event_model_1_regression_table.png",
    "model_1_heatmap_png": "event_model_1_coefficient_heatmap.png",
    "model_1_bar_png": "event_model_1_high_escalation_bar_chart.png",
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Run event-based FX regressions using UK OFSI designation escalation scores."
        )
    )
    parser.add_argument(
        "--ofsi-scores-path",
        default=str(DEFAULT_OFSI_SCORES_PATH),
        help="Path to uk_ofsi_designations_sentiment_scores.csv.",
    )
    parser.add_argument(
        "--fx-path",
        default=str(DEFAULT_FX_PATH),
        help="Path to fx_daily.csv.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory where event-study outputs will be written.",
    )
    parser.add_argument(
        "--currency",
        nargs="*",
        default=DEFAULT_CURRENCIES,
        help="Currency labels to estimate.",
    )
    parser.add_argument(
        "--high-quantile",
        type=float,
        default=0.9,
        help="Quantile cut-off for high-escalation days among positive daily escalation days.",
    )
    parser.add_argument(
        "--hac-lags",
        type=int,
        default=3,
        help="Maximum lags for HAC standard errors.",
    )
    return parser


def load_ofsi_daily_signals(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    required_columns = {"announcement_id", "date", "escalation_score"}
    missing_columns = sorted(required_columns - set(df.columns))
    if missing_columns:
        missing_text = ", ".join(missing_columns)
        raise ValueError(f"{path} is missing required columns: {missing_text}")

    df["date"] = pd.to_datetime(df["date"])
    df["escalation_score"] = pd.to_numeric(df["escalation_score"], errors="coerce").fillna(0.0)

    daily = (
        df.groupby("date", as_index=False)
        .agg(
            designation_count=("announcement_id", "count"),
            daily_escalation_score=("escalation_score", "sum"),
            avg_escalation_score=("escalation_score", "mean"),
            max_escalation_score=("escalation_score", "max"),
        )
        .sort_values("date")
        .reset_index(drop=True)
    )
    daily["sanctions_event"] = (daily["designation_count"] > 0).astype(int)
    return daily


def build_event_series(
    ofsi_daily: pd.DataFrame,
    fx_df: pd.DataFrame,
    high_quantile: float,
) -> tuple[pd.DataFrame, dict]:
    fx_dates = pd.to_datetime(fx_df["date"])
    calendar = pd.DataFrame(
        {"date": pd.date_range(fx_dates.min(), fx_dates.max(), freq="D")}
    )

    daily = calendar.merge(ofsi_daily, on="date", how="left")
    fill_zero_columns = [
        "designation_count",
        "daily_escalation_score",
        "avg_escalation_score",
        "max_escalation_score",
        "sanctions_event",
    ]
    for column in fill_zero_columns:
        daily[column] = pd.to_numeric(daily[column], errors="coerce").fillna(0.0)

    positive_scores = daily.loc[daily["daily_escalation_score"] > 0, "daily_escalation_score"]
    if positive_scores.empty:
        raise ValueError("No positive OFSI daily escalation scores were found.")

    high_threshold = float(positive_scores.quantile(high_quantile))
    daily["high_escalation_day"] = (
        (daily["daily_escalation_score"] >= high_threshold)
        & (daily["daily_escalation_score"] > 0)
    ).astype(int)
    daily["zero_escalation_day"] = (daily["daily_escalation_score"] == 0).astype(int)

    metadata = {
        "high_quantile": high_quantile,
        "high_threshold": high_threshold,
        "calendar_days": int(len(daily)),
        "positive_escalation_days": int((daily["daily_escalation_score"] > 0).sum()),
        "high_escalation_days": int(daily["high_escalation_day"].sum()),
        "zero_escalation_days": int(daily["zero_escalation_day"].sum()),
        "aggregation_rule": (
            "Daily escalation is the sum of designation-level escalation_score values "
            "from uk_ofsi_designations_sentiment_scores.csv."
        ),
        "comparison_note": (
            "High-escalation days are defined as the top quantile among positive daily "
            "escalation days. Zero-score days are the bottom comparison group."
        ),
        "identification_note": (
            "The retained event-study specification excludes the earlier interaction model "
            "because the interaction term was mechanically identical to the high-escalation "
            "indicator in this OFSI-only setup."
        ),
    }
    return daily, metadata


def prepare_panel(
    event_series: pd.DataFrame,
    fx_df: pd.DataFrame,
) -> pd.DataFrame:
    fx = fx_df.copy()
    fx["date"] = pd.to_datetime(fx["date"])
    fx["log_return"] = pd.to_numeric(fx["log_return"], errors="coerce")
    fx = fx.sort_values(["label", "date"]).reset_index(drop=True)

    grouped_returns = fx.groupby("label")["log_return"]
    fx["return_t1"] = grouped_returns.shift(-1)

    panel = fx.merge(event_series, on="date", how="left", validate="many_to_one")
    fill_zero_columns = [
        "designation_count",
        "daily_escalation_score",
        "avg_escalation_score",
        "max_escalation_score",
        "sanctions_event",
        "high_escalation_day",
        "zero_escalation_day",
    ]
    for column in fill_zero_columns:
        panel[column] = pd.to_numeric(panel[column], errors="coerce").fillna(0.0)

    panel["sanctions_event"] = panel["sanctions_event"].astype(int)
    panel["high_escalation_day"] = panel["high_escalation_day"].astype(int)
    panel["zero_escalation_day"] = panel["zero_escalation_day"].astype(int)
    return panel


def run_regression(
    panel_df: pd.DataFrame,
    y_var: str,
    x_vars: list[str],
    currency_label: str,
    model_name: str,
    hac_lags: int,
) -> dict:
    regression_data = (
        panel_df.loc[panel_df["label"] == currency_label, ["date", "label", y_var, *x_vars]]
        .dropna()
        .copy()
    )
    if regression_data.empty:
        raise ValueError(f"No observations available for {currency_label}.")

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
        "summary_text": summary_text,
        "coefficients": pd.DataFrame(coefficient_rows),
    }


def run_all_models(
    panel_df: pd.DataFrame,
    currency_list: list[str],
    hac_lags: int,
    metadata: dict,
) -> tuple[pd.DataFrame, str]:
    coefficient_frames: list[pd.DataFrame] = []
    summary_blocks = [
        "Event-based FX regressions using UK OFSI designations",
        json.dumps(metadata, indent=2),
    ]

    for currency_label in currency_list:
        currency_panel = panel_df.loc[panel_df["label"] == currency_label].copy()
        summary_blocks.append("=" * 100)
        summary_blocks.append(f"Currency: {currency_label}")
        summary_blocks.append(f"Panel rows before regression filtering: {len(currency_panel)}")

        for spec in MODEL_SPECS:
            regression_output = run_regression(
                panel_df=panel_df,
                y_var=spec["y_var"],
                x_vars=spec["x_vars"],
                currency_label=currency_label,
                model_name=spec["model_name"],
                hac_lags=hac_lags,
            )
            coefficient_frames.append(regression_output["coefficients"])
            summary_blocks.append("-" * 100)
            summary_blocks.append(
                f"{spec['model_name']} | dependent variable: {spec['y_var']} | "
                f"regressors: {', '.join(spec['x_vars'])}"
            )
            summary_blocks.append(regression_output["summary_text"])

    coefficients_df = pd.concat(coefficient_frames, ignore_index=True)
    summary_text = "\n".join(summary_blocks)
    return coefficients_df, summary_text


def format_coefficient(coefficient: float, t_stat: float) -> str:
    return f"{coefficient:.5f} ({t_stat:.2f})"


def build_regression_table(coefficients_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    subset = coefficients_df.loc[coefficients_df["model_name"] == model_name].copy()
    if subset.empty:
        raise ValueError(f"No coefficients found for {model_name}.")

    subset["currency_label"] = pd.Categorical(
        subset["currency_label"],
        categories=DEFAULT_CURRENCIES,
        ordered=True,
    )
    subset["term"] = pd.Categorical(
        subset["term"],
        categories=MODEL_TERM_ORDER[model_name],
        ordered=True,
    )
    subset = subset.sort_values(["term", "currency_label"])
    subset["display_value"] = subset.apply(
        lambda row: format_coefficient(row["coefficient"], row["t_stat"]),
        axis=1,
    )

    table = subset.pivot(index="term", columns="currency_label", values="display_value")
    table = table.reindex(index=MODEL_TERM_ORDER[model_name], columns=DEFAULT_CURRENCIES)
    table.index = [TERM_LABELS.get(index, index) for index in table.index]
    return table


def save_table_csv(table_df: pd.DataFrame, output_path: Path) -> None:
    table_df.to_csv(output_path, index=True, index_label="Variable")


def render_table_png(table_df: pd.DataFrame, title: str, output_path: Path, dpi: int = 300) -> None:
    import matplotlib.pyplot as plt

    n_rows, n_cols = table_df.shape
    fig_width = max(11.5, 1.9 * (n_cols + 1))
    fig_height = max(4.5, 0.75 * (n_rows + 2))

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=dpi)
    fig.patch.set_facecolor("#f8f5ef")
    ax.set_facecolor("#f8f5ef")
    ax.axis("off")

    table = ax.table(
        cellText=table_df.values,
        rowLabels=table_df.index.tolist(),
        colLabels=table_df.columns.tolist(),
        cellLoc="center",
        rowLoc="center",
        loc="center",
        bbox=[0.03, 0.02, 0.94, 0.84],
    )
    table.auto_set_font_size(False)
    table.set_fontsize(10.5)

    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#d8cdbf")
        cell.set_linewidth(0.8)
        if row == 0:
            cell.set_facecolor("#183a37")
            cell.set_text_props(color="white", weight="bold")
        elif col == -1:
            cell.set_facecolor("#efe6d8")
            cell.set_text_props(weight="bold", color="#2d2a26")
        else:
            cell.set_facecolor("#fffdf8" if row % 2 else "#f6efe4")
            cell.set_text_props(color="#2d2a26")

    ax.text(
        0.03,
        0.93,
        title,
        transform=ax.transAxes,
        fontsize=17,
        fontweight="bold",
        color="#183a37",
        ha="left",
        va="bottom",
    )
    ax.text(
        0.03,
        0.89,
        "Cells show coefficient with HAC t-statistic in parentheses",
        transform=ax.transAxes,
        fontsize=10.5,
        color="#5c544a",
        ha="left",
        va="bottom",
    )

    plt.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def build_heatmap_data(coefficients_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    subset = coefficients_df.loc[
        (coefficients_df["model_name"] == model_name)
        & (coefficients_df["term"].isin(MODEL_TERM_ORDER[model_name]))
    ].copy()
    subset["currency_label"] = pd.Categorical(
        subset["currency_label"],
        categories=DEFAULT_CURRENCIES,
        ordered=True,
    )
    subset["term"] = pd.Categorical(
        subset["term"],
        categories=MODEL_TERM_ORDER[model_name],
        ordered=True,
    )
    subset = subset.sort_values(["term", "currency_label"])

    heatmap_df = subset.pivot(index="term", columns="currency_label", values="coefficient")
    heatmap_df = heatmap_df.reindex(index=MODEL_TERM_ORDER[model_name], columns=DEFAULT_CURRENCIES)
    heatmap_df.index = [TERM_LABELS.get(index, index) for index in heatmap_df.index]
    return heatmap_df


def render_heatmap_png(
    heatmap_df: pd.DataFrame,
    output_path: Path,
    title: str,
    dpi: int = 300,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    values = heatmap_df.values.astype(float)
    finite_values = values[~pd.isna(values)]
    max_abs = float(np.nanmax(np.abs(finite_values))) if finite_values.size else 0.0
    if max_abs == 0:
        max_abs = 1.0

    fig, ax = plt.subplots(figsize=(10.5, 5.5), dpi=dpi)
    fig.patch.set_facecolor("#f8f5ef")
    ax.set_facecolor("#f8f5ef")

    image = ax.imshow(values, cmap="RdBu_r", aspect="auto", vmin=-max_abs, vmax=max_abs)
    ax.set_xticks(range(len(heatmap_df.columns)))
    ax.set_xticklabels(heatmap_df.columns, rotation=25, ha="right", fontsize=10.5)
    ax.set_yticks(range(len(heatmap_df.index)))
    ax.set_yticklabels(heatmap_df.index, fontsize=11)
    ax.set_title(title, fontsize=17, fontweight="bold", color="#183a37", pad=16)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            if pd.isna(value):
                display_value = "NA"
                text_color = "#2d2a26"
            else:
                display_value = f"{value:.4f}"
                text_color = "white" if abs(value) > (0.45 * max_abs) else "#2d2a26"
            ax.text(
                j,
                i,
                display_value,
                ha="center",
                va="center",
                fontsize=9.5,
                color=text_color,
            )

    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(image, ax=ax, fraction=0.04, pad=0.04)
    cbar.set_label("Coefficient", fontsize=11, color="#2d2a26")
    cbar.ax.tick_params(labelsize=9)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def render_bar_chart_png(
    coefficients_df: pd.DataFrame,
    model_name: str,
    term: str,
    title: str,
    output_path: Path,
    dpi: int = 300,
) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    subset = coefficients_df.loc[
        (coefficients_df["model_name"] == model_name)
        & (coefficients_df["term"] == term)
    ].copy()
    subset["currency_label"] = pd.Categorical(
        subset["currency_label"],
        categories=DEFAULT_CURRENCIES,
        ordered=True,
    )
    subset = subset.sort_values("currency_label")

    coefficients = subset["coefficient"].to_numpy()
    labels = subset["currency_label"].tolist()
    colors = ["#2f7d6e" if value >= 0 else "#c65a46" for value in coefficients]

    fig, ax = plt.subplots(figsize=(10.5, 6), dpi=dpi)
    fig.patch.set_facecolor("#f8f5ef")
    ax.set_facecolor("#f8f5ef")

    x = np.arange(len(labels))
    bars = ax.bar(x, coefficients, color=colors, width=0.66, edgecolor="#2d2a26", linewidth=0.5)
    ax.axhline(0, color="#2d2a26", linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=20, ha="right", fontsize=10.5)
    ax.set_ylabel("Coefficient", fontsize=12, color="#2d2a26")
    ax.set_title(title, fontsize=17, fontweight="bold", color="#183a37", pad=16)

    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_abs = max(abs(coefficients.min()), abs(coefficients.max())) if len(coefficients) else 0.0
    offset = 0.04 * max_abs if max_abs else 0.001
    for bar, value in zip(bars, coefficients):
        y = value + (offset if value >= 0 else -offset)
        va = "bottom" if value >= 0 else "top"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            f"{value:.4f}",
            ha="center",
            va=va,
            fontsize=9.5,
            color="#2d2a26",
        )

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def write_outputs(
    output_dir: Path,
    panel_df: pd.DataFrame,
    coefficients_df: pd.DataFrame,
    summary_text: str,
    metadata: dict,
) -> dict[str, Path]:
    outputs = {
        "panel": output_dir / PANEL_FILENAME,
        "coefficients": output_dir / COEFFICIENTS_FILENAME,
        "summaries": output_dir / SUMMARIES_FILENAME,
        "metadata": output_dir / METADATA_FILENAME,
        "model_1_csv": output_dir / TABLE_OUTPUTS["model_1_csv"],
        "model_1_png": output_dir / TABLE_OUTPUTS["model_1_png"],
        "model_1_heatmap_png": output_dir / TABLE_OUTPUTS["model_1_heatmap_png"],
        "model_1_bar_png": output_dir / TABLE_OUTPUTS["model_1_bar_png"],
    }

    panel_to_write = panel_df.copy()
    panel_to_write["date"] = panel_to_write["date"].dt.date.astype(str)
    panel_to_write.to_csv(outputs["panel"], index=False)
    coefficients_df.to_csv(outputs["coefficients"], index=False)
    outputs["summaries"].write_text(summary_text, encoding="utf-8")
    outputs["metadata"].write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    model_1_table = build_regression_table(coefficients_df, "model_1")
    model_1_heatmap = build_heatmap_data(coefficients_df, "model_1")

    save_table_csv(model_1_table, outputs["model_1_csv"])
    render_table_png(
        model_1_table,
        "Model 1: Next-Day Return Regressions",
        outputs["model_1_png"],
    )
    render_heatmap_png(
        model_1_heatmap,
        outputs["model_1_heatmap_png"],
        "Model 1 Coefficient Heatmap",
    )
    render_bar_chart_png(
        coefficients_df,
        model_name="model_1",
        term="high_escalation_day",
        title="Model 1 High Escalation Coefficient by Currency",
        output_path=outputs["model_1_bar_png"],
    )
    return outputs


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    if not 0 < args.high_quantile < 1:
        raise SystemExit("--high-quantile must be between 0 and 1.")
    if args.hac_lags < 0:
        raise SystemExit("--hac-lags must be non-negative.")

    ensure_directories()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    ofsi_scores_path = Path(args.ofsi_scores_path).expanduser().resolve()
    fx_path = Path(args.fx_path).expanduser().resolve()

    fx_df = pd.read_csv(fx_path)
    available_currencies = sorted(fx_df["label"].dropna().unique().tolist())
    missing_currencies = sorted(set(args.currency) - set(available_currencies))
    if missing_currencies:
        missing_text = ", ".join(missing_currencies)
        raise SystemExit(f"Unknown currency labels requested: {missing_text}")

    fx_df = fx_df.loc[fx_df["label"].isin(args.currency)].copy()
    ofsi_daily = load_ofsi_daily_signals(ofsi_scores_path)
    event_series, metadata = build_event_series(ofsi_daily, fx_df, args.high_quantile)
    panel_df = prepare_panel(event_series, fx_df)
    coefficients_df, summary_text = run_all_models(
        panel_df=panel_df,
        currency_list=args.currency,
        hac_lags=args.hac_lags,
        metadata=metadata,
    )
    outputs = write_outputs(output_dir, panel_df, coefficients_df, summary_text, metadata)

    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
