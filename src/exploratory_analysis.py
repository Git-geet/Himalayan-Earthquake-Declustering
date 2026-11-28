"""Module 2 (part 1) - Exploratory data analysis.

Five figures are produced and stored in ``figures/``:

1. spatial distribution of the earthquakes,
2. annual earthquake frequency,
3. magnitude distribution,
4. magnitude-frequency distribution (incremental and cumulative),
5. Gutenberg-Richter relationship with the fitted b-value and the estimated Mc.
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")  # non-interactive backend: figures are written to files

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .data_preprocessing import load_processed_catalogue
from .magnitude_analysis import (
    cumulative_counts,
    estimate_b_value,
    incremental_counts,
    select_completeness_magnitude,
)
from .utils import load_json, print_section, save_json

BACKGROUND_COLOR = "#2a6f97"
ACCENT_COLOR = "#e76f51"


def _configure_style() -> None:
    """A clean, presentation-friendly matplotlib style."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": config.FIGURE_DPI,
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.labelsize": 10,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
        }
    )


def _save(fig, filename: str) -> str:
    path = config.FIGURES_DIR / filename
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return str(path)


def _magnitude_result(catalogue: pd.DataFrame) -> dict:
    """Load the magnitude analysis, computing and saving it if necessary."""
    path = config.RESULTS_DIR / "magnitude_analysis.json"
    if path.exists():
        return load_json(path)
    print("  magnitude analysis not found - computing Mc and the b-value first")
    result = select_completeness_magnitude(catalogue["magnitude"].to_numpy(dtype=float))
    result["n_catalogue_events"] = int(len(catalogue))
    save_json(path, result)
    return result


def plot_spatial_distribution(catalogue: pd.DataFrame) -> str:
    region = config.STUDY_REGION
    fig, axis = plt.subplots(figsize=(8.2, 6.4))
    scatter = axis.scatter(
        catalogue["longitude"],
        catalogue["latitude"],
        c=catalogue["magnitude"],
        s=8 + 6 * (catalogue["magnitude"] - catalogue["magnitude"].min()),
        cmap="viridis",
        alpha=0.75,
        edgecolor="none",
    )
    colorbar = fig.colorbar(scatter, ax=axis, pad=0.02)
    colorbar.set_label("Magnitude")
    axis.set_xlim(region["lon_min"] - 0.3, region["lon_max"] + 0.3)
    axis.set_ylim(region["lat_min"] - 0.3, region["lat_max"] + 0.3)
    axis.set_xlabel("Longitude (deg E)")
    axis.set_ylabel("Latitude (deg N)")
    axis.set_title(
        "Spatial distribution of earthquakes\n"
        f"{region['name']}, {region['year_start']}-{region['year_end']}, M >= {region['min_magnitude']}"
    )
    return _save(fig, "fig_eda_spatial_distribution.png")


def plot_annual_frequency(catalogue: pd.DataFrame) -> str:
    years = np.arange(catalogue["year"].min(), catalogue["year"].max() + 1)
    counts = catalogue.groupby("year").size().reindex(years, fill_value=0)

    fig, axis = plt.subplots(figsize=(9.0, 4.6))
    axis.bar(years, counts.values, color=BACKGROUND_COLOR, edgecolor="white")
    axis.set_xlabel("Year")
    axis.set_ylabel("Number of earthquakes")
    axis.set_title("Annual earthquake frequency")
    axis.set_xticks(years)
    axis.set_xticklabels(years, rotation=60)
    for year, count in zip(years, counts.values):
        if count > 0:
            axis.text(year, count, str(int(count)), ha="center", va="bottom", fontsize=7)
    return _save(fig, "fig_eda_annual_frequency.png")


def plot_magnitude_histogram(catalogue: pd.DataFrame, magnitude_result: dict) -> str:
    bin_width = float(config.MAGNITUDE_BIN_WIDTH)
    bins = np.arange(
        math.floor(catalogue["magnitude"].min() / bin_width) * bin_width,
        catalogue["magnitude"].max() + bin_width,
        bin_width,
    )
    fig, axis = plt.subplots(figsize=(8.0, 4.6))
    axis.hist(catalogue["magnitude"], bins=bins, color=BACKGROUND_COLOR, edgecolor="white")
    axis.axvline(
        magnitude_result["selected_mc"],
        color=ACCENT_COLOR,
        linestyle="--",
        linewidth=1.6,
        label=f"Mc = {magnitude_result['selected_mc']:.2f}",
    )
    axis.set_xlabel("Magnitude")
    axis.set_ylabel("Number of earthquakes")
    axis.set_title("Earthquake magnitude distribution")
    axis.legend()
    return _save(fig, "fig_eda_magnitude_histogram.png")


def plot_magnitude_frequency(catalogue: pd.DataFrame, magnitude_result: dict) -> str:
    bin_width = float(config.MAGNITUDE_BIN_WIDTH)
    magnitudes = catalogue["magnitude"].to_numpy(dtype=float)
    centres, incremental = incremental_counts(magnitudes, bin_width)
    _, cumulative = cumulative_counts(magnitudes, bin_width)

    fig, axis = plt.subplots(figsize=(8.0, 5.0))
    axis.semilogy(centres, np.maximum(incremental, 0.5), "o", markersize=3.5, label="Incremental")
    axis.semilogy(centres, np.maximum(cumulative, 0.5), "s", markersize=3.5, label="Cumulative")
    axis.axvline(magnitude_result["selected_mc"], color=ACCENT_COLOR, linestyle="--", linewidth=1.5,
                 label=f"Mc = {magnitude_result['selected_mc']:.2f}")
    axis.set_xlabel("Magnitude")
    axis.set_ylabel("Number of earthquakes (>= M)")
    axis.set_title("Magnitude-frequency distribution")
    axis.legend()
    return _save(fig, "fig_eda_magnitude_frequency.png")


def plot_gutenberg_richter(catalogue: pd.DataFrame, magnitude_result: dict) -> str:
    bin_width = float(config.MAGNITUDE_BIN_WIDTH)
    magnitudes = catalogue["magnitude"].to_numpy(dtype=float)
    centres, cumulative = cumulative_counts(magnitudes, bin_width)

    mc = float(magnitude_result["selected_mc"])
    b_value = float(magnitude_result["b_value"])
    a_value = float(magnitude_result["a_value"])

    mask = (centres >= mc) & (cumulative > 0)
    model_x = np.linspace(mc, centres.max(), 100)
    model_y = 10.0 ** (a_value - b_value * model_x)

    fig, axis = plt.subplots(figsize=(8.0, 5.0))
    axis.semilogy(centres[mask], cumulative[mask], "o", color=BACKGROUND_COLOR, markersize=5,
                  label="Observed cumulative counts")
    axis.semilogy(model_x, model_y, "-", color=ACCENT_COLOR, linewidth=1.8,
                  label=f"GR fit: b = {b_value:.2f} +/- {magnitude_result['b_uncertainty']:.2f}")
    axis.axvline(mc, color="grey", linestyle="--", linewidth=1.2, label=f"Mc = {mc:.2f}")
    axis.set_xlabel("Magnitude")
    axis.set_ylabel("Cumulative number of earthquakes N(>= M)")
    axis.set_title("Gutenberg-Richter relationship")
    axis.legend()
    return _save(fig, "fig_eda_gutenberg_richter.png")


def run_eda() -> dict:
    """Menu option 2 - exploratory analysis and magnitude statistics plots."""
    print_section("Module 2 - Exploratory data analysis")
    config.ensure_directories()
    _configure_style()

    catalogue = load_processed_catalogue()
    magnitude_result = _magnitude_result(catalogue)

    paths = [
        plot_spatial_distribution(catalogue),
        plot_annual_frequency(catalogue),
        plot_magnitude_histogram(catalogue, magnitude_result),
        plot_magnitude_frequency(catalogue, magnitude_result),
        plot_gutenberg_richter(catalogue, magnitude_result),
    ]

    years = np.arange(catalogue["year"].min(), catalogue["year"].max() + 1)
    annual = catalogue.groupby("year").size().reindex(years, fill_value=0)

    summary = {
        "n_events": int(len(catalogue)),
        "magnitude_min": float(catalogue["magnitude"].min()),
        "magnitude_max": float(catalogue["magnitude"].max()),
        "mean_magnitude": float(catalogue["magnitude"].mean()),
        "median_magnitude": float(catalogue["magnitude"].median()),
        "start_time": str(catalogue["time"].min()),
        "end_time": str(catalogue["time"].max()),
        "annual_counts": {int(year): int(count) for year, count in zip(years, annual.values)},
        "mean_annual_rate": float(annual.mean()),
        "max_annual_rate": int(annual.max()),
        "max_annual_year": int(annual.idxmax()),
        "magnitude_of_completeness": float(magnitude_result["selected_mc"]),
        "b_value": float(magnitude_result["b_value"]),
        "b_uncertainty": float(magnitude_result["b_uncertainty"]),
        "a_value": float(magnitude_result["a_value"]),
        "figures": paths,
    }
    save_json(config.RESULTS_DIR / "eda_summary.json", summary)

    print(f"Events                 : {summary['n_events']}")
    print(f"Time span              : {summary['start_time']} -> {summary['end_time']}")
    print(f"Magnitude range        : {summary['magnitude_min']:.2f} - {summary['magnitude_max']:.2f}")
    print(f"Mean annual rate       : {summary['mean_annual_rate']:.1f} events/year")
    print(f"Most active year       : {summary['max_annual_year']} ({summary['max_annual_rate']} events)")
    print(f"Magnitude of completeness Mc : {summary['magnitude_of_completeness']:.2f}")
    print(f"b-value                : {summary['b_value']:.3f} +/- {summary['b_uncertainty']:.3f}")
    print()
    for path in paths:
        print(f"  figure saved: {path}")
    return summary


if __name__ == "__main__":  # pragma: no cover
    run_eda()
