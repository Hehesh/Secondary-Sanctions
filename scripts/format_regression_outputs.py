from __future__ import annotations

import argparse
import os
import tempfile
from pathlib import Path

import pandas as pd

from common import TIME_SERIES_DIR, ensure_directories


os.environ.setdefault(
    "MPLCONFIGDIR",
    str(Path(tempfile.gettempdir()) / "sanctions-matplotlib-cache"),
)


DEFAULT_COEFFICIENTS_PATH = TIME_SERIES_DIR / "fx_regression_coefficients.csv"

CURRENCY_ORDER = [
    "USD/CNY",
    "USD/INR",
    "USD/TRY",
    "USD/AED",
    "EUR/USD",
    "USD/ILS",
    "DXY",
    "USD/RUB",
]

MODEL_TERM_ORDER = {
    "model_1": [
        "const",
        "escalation_score",
        "uncertainty_score",
        "sanctions_event",
        "sanctions_lag1",
    ],
    "model_3": [
        "const",
        "escalation_score",
        "uncertainty_score",
        "sanctions_event",
        "sanctions_lag1",
    ],
}

TERM_LABELS = {
    "const": "Intercept",
    "escalation_score": "Escalation",
    "uncertainty_score": "Uncertainty",
    "sanctions_event": "Sanctions Event",
    "sanctions_lag1": "Sanctions Lag 1",
}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Format regression outputs into slide-ready tables and charts."
    )
    parser.add_argument(
        "--coefficients-path",
        default=str(DEFAULT_COEFFICIENTS_PATH),
        help="Path to fx_regression_coefficients.csv.",
    )
    parser.add_argument(
        "--output-dir",
        default=str(TIME_SERIES_DIR),
        help="Directory where tables and charts will be written.",
    )
    return parser


def format_coefficient(coefficient: float, t_stat: float) -> str:
    return f"{coefficient:.5f} ({t_stat:.2f})"


def build_regression_table(coefficients_df: pd.DataFrame, model_name: str) -> pd.DataFrame:
    subset = coefficients_df.loc[coefficients_df["model_name"] == model_name].copy()
    if subset.empty:
        raise ValueError(f"No coefficients found for {model_name}.")

    subset["currency_label"] = pd.Categorical(
        subset["currency_label"],
        categories=CURRENCY_ORDER,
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
    table = table.reindex(index=MODEL_TERM_ORDER[model_name], columns=CURRENCY_ORDER)
    table.index = [TERM_LABELS.get(index, index) for index in table.index]
    return table


def save_table_csv(table_df: pd.DataFrame, output_path: Path) -> None:
    table_df.to_csv(output_path, index=True, index_label="Variable")


def render_table_png(table_df: pd.DataFrame, title: str, output_path: Path, dpi: int = 300) -> None:
    import matplotlib.pyplot as plt

    n_rows, n_cols = table_df.shape
    fig_width = max(14, 1.9 * (n_cols + 1))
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
        fontsize=18,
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
        categories=CURRENCY_ORDER,
        ordered=True,
    )
    subset["term"] = pd.Categorical(
        subset["term"],
        categories=MODEL_TERM_ORDER[model_name],
        ordered=True,
    )
    subset = subset.sort_values(["term", "currency_label"])

    heatmap_df = subset.pivot(index="term", columns="currency_label", values="coefficient")
    heatmap_df = heatmap_df.reindex(index=MODEL_TERM_ORDER[model_name], columns=CURRENCY_ORDER)
    heatmap_df.index = [TERM_LABELS.get(index, index) for index in heatmap_df.index]
    return heatmap_df


def render_heatmap_png(heatmap_df: pd.DataFrame, output_path: Path, dpi: int = 300) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    values = heatmap_df.values.astype(float)
    max_abs = float(np.nanmax(np.abs(values))) if values.size else 0.0
    if max_abs == 0:
        max_abs = 1.0

    fig, ax = plt.subplots(figsize=(14, 6), dpi=dpi)
    fig.patch.set_facecolor("#f8f5ef")
    ax.set_facecolor("#f8f5ef")

    image = ax.imshow(values, cmap="RdBu_r", aspect="auto", vmin=-max_abs, vmax=max_abs)

    ax.set_xticks(range(len(heatmap_df.columns)))
    ax.set_xticklabels(heatmap_df.columns, rotation=30, ha="right", fontsize=10)
    ax.set_yticks(range(len(heatmap_df.index)))
    ax.set_yticklabels(heatmap_df.index, fontsize=11)
    ax.set_title(
        "Model 1 Coefficient Heatmap",
        fontsize=18,
        fontweight="bold",
        color="#183a37",
        pad=16,
    )

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            value = values[i, j]
            text_color = "white" if abs(value) > (0.45 * max_abs) else "#2d2a26"
            ax.text(
                j,
                i,
                f"{value:.4f}",
                ha="center",
                va="center",
                fontsize=9.5,
                color=text_color,
            )

    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(image, ax=ax, fraction=0.035, pad=0.03)
    cbar.set_label("Coefficient", fontsize=11, color="#2d2a26")
    cbar.ax.tick_params(labelsize=9)

    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def render_bar_chart_png(coefficients_df: pd.DataFrame, output_path: Path, dpi: int = 300) -> None:
    import matplotlib.pyplot as plt
    import numpy as np

    subset = coefficients_df.loc[
        (coefficients_df["model_name"] == "model_1")
        & (coefficients_df["term"] == "escalation_score")
    ].copy()
    subset["currency_label"] = pd.Categorical(
        subset["currency_label"],
        categories=CURRENCY_ORDER,
        ordered=True,
    )
    subset = subset.sort_values("currency_label")

    coefficients = subset["coefficient"].to_numpy()
    labels = subset["currency_label"].tolist()
    colors = ["#2f7d6e" if value >= 0 else "#c65a46" for value in coefficients]

    fig, ax = plt.subplots(figsize=(13.5, 7), dpi=dpi)
    fig.patch.set_facecolor("#f8f5ef")
    ax.set_facecolor("#f8f5ef")

    x = np.arange(len(labels))
    bars = ax.bar(x, coefficients, color=colors, width=0.68, edgecolor="#2d2a26", linewidth=0.5)
    ax.axhline(0, color="#2d2a26", linewidth=1)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=25, ha="right", fontsize=10.5)
    ax.set_ylabel("Coefficient", fontsize=12, color="#2d2a26")
    ax.set_title(
        "Model 1 Escalation Coefficient by Currency",
        fontsize=18,
        fontweight="bold",
        color="#183a37",
        pad=16,
    )

    ax.grid(axis="y", linestyle="--", linewidth=0.6, alpha=0.35)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    max_abs = max(abs(coefficients.min()), abs(coefficients.max())) if len(coefficients) else 0
    for bar, value in zip(bars, coefficients):
        y = value + (0.04 * max_abs if value >= 0 else -0.06 * max_abs)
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


def main() -> int:
    parser = build_arg_parser()
    args = parser.parse_args()

    ensure_directories()
    output_dir = Path(args.output_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    coefficients_df = pd.read_csv(args.coefficients_path)

    model_1_table = build_regression_table(coefficients_df, "model_1")
    model_3_table = build_regression_table(coefficients_df, "model_3")
    model_1_heatmap = build_heatmap_data(coefficients_df, "model_1")

    outputs = {
        "model_1_table_csv": output_dir / "model_1_regression_table.csv",
        "model_1_table_png": output_dir / "model_1_regression_table.png",
        "model_3_table_csv": output_dir / "model_3_regression_table.csv",
        "model_3_table_png": output_dir / "model_3_regression_table.png",
        "model_1_heatmap_png": output_dir / "model_1_coefficient_heatmap.png",
        "model_1_escalation_bar_png": output_dir / "model_1_escalation_bar_chart.png",
    }

    save_table_csv(model_1_table, outputs["model_1_table_csv"])
    save_table_csv(model_3_table, outputs["model_3_table_csv"])
    render_table_png(model_1_table, "Model 1: Next-Day Return Regressions", outputs["model_1_table_png"])
    render_table_png(model_3_table, "Model 3: Three-Day Return Regressions", outputs["model_3_table_png"])
    render_heatmap_png(model_1_heatmap, outputs["model_1_heatmap_png"])
    render_bar_chart_png(coefficients_df, outputs["model_1_escalation_bar_png"])

    for name, path in outputs.items():
        print(f"{name}: {path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
