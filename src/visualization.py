"""Module 9 - Final results and presentation figures.

This module reads the results written by the earlier stages and produces the
complete set of figures used in the project presentation:

1. original catalogue map,
2. background-earthquake map,
3. triggered-earthquake map,
4. annual frequency, original versus declustered,
5. magnitude-frequency comparison,
6. model performance,
7. confusion matrix,
8. feature importance,
9. comparison of ML, NND and stochastic declustering,
10. magnitude against time,
11. NND proximity distribution with the declustering threshold,
12. Gutenberg-Richter relation of the background and triggered populations,
13. the fitted ETAS kernels.
"""

from __future__ import annotations

import math

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from . import config
from .data_preprocessing import load_processed_catalogue
from .magnitude_analysis import cumulative_counts, estimate_b_value, magnitude_bin_edges
from .utils import MissingPrerequisite, load_json, print_section, save_json

COLOR_ORIGINAL = "#1f4e79"
COLOR_BACKGROUND = "#2a9d8f"
COLOR_TRIGGERED = "#e76f51"
COLOR_ACCENT = "#264653"


def _configure_style() -> None:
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


def _cumulative_on_grid(values: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Cumulative counts N(>= M) evaluated on a fixed magnitude grid.

    Using one common grid guarantees that every curve of a figure has the same
    length, even when the subsets span different magnitude ranges.
    """
    counts, _ = np.histogram(np.asarray(values, dtype=float), bins=edges)
    return np.cumsum(counts[::-1])[::-1].astype(float)


def _save(fig, filename: str, description: str, index: list[dict]) -> str:
    path = config.FIGURES_DIR / filename
    fig.savefig(path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    index.append({"file": filename, "description": description})
    return str(path)


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------
def _load_inputs() -> dict:
    required = {
        "classification": config.CLASSIFICATION_DIR / "real_classification.csv",
        "metrics": config.RESULTS_DIR / "training_metrics.json",
        "validation": config.RESULTS_DIR / "validation_summary.json",
        "comparison": config.COMPARISON_DIR / "comparison_summary.json",
        "magnitude": config.RESULTS_DIR / "magnitude_analysis.json",
        "etas": config.RESULTS_DIR / "etas_parameters.json",
        "nnd": config.COMPARISON_DIR / "nnd_results.csv",
        "sd": config.COMPARISON_DIR / "sd_results.csv",
    }
    missing = [f"{name}: {path}" for name, path in required.items() if not path.exists()]
    if missing:
        raise MissingPrerequisite(
            "Some results required for the final figures are missing:\n  "
            + "\n  ".join(missing)
            + "\nPlease run menu options 3 to 10 first (or option 12 for the complete workflow)."
        )

    return {
        "catalogue": load_processed_catalogue(),
        "classification": pd.read_csv(required["classification"]),
        "metrics": load_json(required["metrics"]),
        "validation": load_json(required["validation"]),
        "comparison": load_json(required["comparison"]),
        "magnitude": load_json(required["magnitude"]),
        "etas": load_json(required["etas"]),
        "nnd": pd.read_csv(required["nnd"]),
        "sd": pd.read_csv(required["sd"]),
    }


# ---------------------------------------------------------------------------
# Individual figures
# ---------------------------------------------------------------------------
def _map_figure(frame: pd.DataFrame, title: str, color: str, filename: str,
                description: str, index: list[dict], scale: float = 2.0) -> str:
    region = config.STUDY_REGION
    fig, axis = plt.subplots(figsize=(7.6, 6.0))
    magnitudes = frame["magnitude"].to_numpy(dtype=float)
    sizes = 6.0 + scale * np.clip(magnitudes - magnitudes.min(), 0.0, None) ** 2
    scatter = axis.scatter(
        frame["longitude"], frame["latitude"], c=magnitudes, s=sizes,
        cmap="viridis", alpha=0.75, edgecolor="none",
    )
    colorbar = fig.colorbar(scatter, ax=axis, pad=0.02)
    colorbar.set_label("Magnitude")
    axis.set_xlim(region["lon_min"] - 0.3, region["lon_max"] + 0.3)
    axis.set_ylim(region["lat_min"] - 0.3, region["lat_max"] + 0.3)
    axis.set_xlabel("Longitude (deg E)")
    axis.set_ylabel("Latitude (deg N)")
    axis.set_title(f"{title}\n({len(frame)} earthquakes)")
    axis.text(
        0.02, 0.02,
        f"M >= {magnitudes.min():.1f}" if len(frame) else "no events",
        transform=axis.transAxes, fontsize=8, color=COLOR_ACCENT,
    )
    return _save(fig, filename, description, index)


def _annual_frequency(classification: pd.DataFrame, index: list[dict]) -> str:
    years = pd.to_datetime(classification["time"]).dt.year
    frame = pd.DataFrame(
        {
            "year": years,
            "background": (classification["ml_label"] == 0).astype(int),
            "triggered": (classification["ml_label"] == 1).astype(int),
            "original": (classification["ml_label"] >= 0).astype(int),
        }
    )
    grouped = frame.groupby("year")[["original", "background", "triggered"]].sum()
    grouped = grouped.reindex(
        np.arange(grouped.index.min(), grouped.index.max() + 1), fill_value=0
    )

    fig, axis = plt.subplots(figsize=(10.0, 5.0))
    width = 0.28
    positions = np.arange(len(grouped))
    axis.bar(positions - width, grouped["original"], width, label="Original catalogue",
             color=COLOR_ORIGINAL, alpha=0.55)
    axis.bar(positions, grouped["background"], width, label="Background (ML declustered)",
             color=COLOR_BACKGROUND)
    axis.bar(positions + width, grouped["triggered"], width, label="Triggered (ML)",
             color=COLOR_TRIGGERED)
    axis.set_xticks(positions)
    axis.set_xticklabels(grouped.index, rotation=60)
    axis.set_xlabel("Year")
    axis.set_ylabel("Number of earthquakes")
    axis.set_title("Annual earthquake frequency: original versus declustered catalogue")
    axis.legend()
    return _save(
        fig,
        "fig04_annual_frequency_original_vs_declustered.png",
        "Annual counts of the original, background and triggered populations",
        index,
    )


def _magnitude_frequency(classification: pd.DataFrame, magnitude_result: dict,
                         index: list[dict]) -> str:
    bin_width = float(config.MAGNITUDE_BIN_WIDTH)
    original = classification["magnitude"].to_numpy(dtype=float)
    background = classification.loc[classification["ml_label"] == 0, "magnitude"].to_numpy(dtype=float)
    triggered = classification.loc[classification["ml_label"] == 1, "magnitude"].to_numpy(dtype=float)

    edges = magnitude_bin_edges(original, bin_width)
    centres = 0.5 * (edges[:-1] + edges[1:])
    counts_original = _cumulative_on_grid(original, edges)
    counts_background = _cumulative_on_grid(background, edges)
    counts_triggered = _cumulative_on_grid(triggered, edges)

    fig, axis = plt.subplots(figsize=(8.4, 5.2))
    axis.semilogy(centres, np.maximum(counts_original, 0.5), "o-", markersize=3.5,
                  color=COLOR_ORIGINAL, label="Original catalogue")
    axis.semilogy(centres, np.maximum(counts_background, 0.5), "s-", markersize=3.5,
                  color=COLOR_BACKGROUND, label="Background (ML)")
    axis.semilogy(centres, np.maximum(counts_triggered, 0.5), "^-", markersize=3.5,
                  color=COLOR_TRIGGERED, label="Triggered (ML)")
    axis.axvline(magnitude_result["selected_mc"], color="grey", linestyle="--", linewidth=1.2,
                 label=f"Mc = {magnitude_result['selected_mc']:.2f}")
    axis.set_xlabel("Magnitude")
    axis.set_ylabel("Cumulative number of earthquakes (>= M)")
    axis.set_title("Magnitude-frequency comparison")
    axis.legend()
    return _save(
        fig,
        "fig05_magnitude_frequency_comparison.png",
        "Cumulative magnitude-frequency curves of the original, background and triggered sets",
        index,
    )


def _model_performance(metrics: dict, index: list[dict]) -> str:
    metric_names = ["accuracy", "precision", "recall", "f1"]
    train_values = [metrics["training"][name] for name in metric_names]
    test_values = [metrics["testing"][name] for name in metric_names]

    fig, axis = plt.subplots(figsize=(8.0, 4.8))
    positions = np.arange(len(metric_names))
    width = 0.36
    bars_train = axis.bar(positions - width / 2, train_values, width, label="Training catalogues",
                          color=COLOR_ORIGINAL, alpha=0.85)
    bars_test = axis.bar(positions + width / 2, test_values, width, label="Testing catalogues",
                         color=COLOR_BACKGROUND)
    axis.set_xticks(positions)
    axis.set_xticklabels([name.capitalize() for name in metric_names])
    axis.set_ylim(0.0, 1.05)
    axis.set_ylabel("Score")
    axis.set_title("Random Forest model performance on labelled synthetic catalogues")
    axis.legend(loc="lower right")
    for bars in (bars_train, bars_test):
        for bar in bars:
            height = bar.get_height()
            axis.text(bar.get_x() + bar.get_width() / 2, height + 0.01, f"{height:.3f}",
                      ha="center", va="bottom", fontsize=8)
    per_catalogue = metrics.get("per_catalogue", {})
    if per_catalogue:
        axis.text(
            0.02, 0.03,
            f"Per-catalogue accuracy: {per_catalogue['mean_accuracy']:.3f} "
            f"+/- {per_catalogue['std_accuracy']:.3f}",
            transform=axis.transAxes, fontsize=8, color=COLOR_ACCENT,
        )
    return _save(
        fig,
        "fig06_model_performance.png",
        "Accuracy, precision, recall and F1 on the training and testing synthetic catalogues",
        index,
    )


def _confusion_matrix(metrics: dict, index: list[dict]) -> str:
    matrix = np.asarray(metrics["testing"]["confusion_matrix"], dtype=float)
    fig, axis = plt.subplots(figsize=(5.6, 4.8))
    image = axis.imshow(matrix, cmap="Blues")
    fig.colorbar(image, ax=axis, pad=0.03, label="Number of events")
    labels = ["background", "triggered"]
    axis.set_xticks([0, 1])
    axis.set_yticks([0, 1])
    axis.set_xticklabels([f"predicted\n{name}" for name in labels])
    axis.set_yticklabels([f"true\n{name}" for name in labels])
    threshold = matrix.max() / 2.0 if matrix.size else 0.0
    for row in range(2):
        for column in range(2):
            axis.text(
                column, row, f"{int(matrix[row, column]):,}",
                ha="center", va="center", fontsize=13,
                color="white" if matrix[row, column] > threshold else "black",
            )
    axis.set_title("Confusion matrix (held-out synthetic catalogues)")
    axis.grid(False)
    return _save(
        fig,
        "fig07_confusion_matrix.png",
        "Confusion matrix of the Random Forest on the synthetic test catalogues",
        index,
    )


def _feature_importance(metrics: dict, index: list[dict]) -> str:
    rows = metrics["feature_importance"][:20]
    names = [row["feature"] for row in rows][::-1]
    values = [row["importance"] for row in rows][::-1]

    fig, axis = plt.subplots(figsize=(8.0, 6.4))
    axis.barh(names, values, color=COLOR_BACKGROUND)
    axis.set_xlabel("Feature importance (mean decrease in impurity)")
    axis.set_title("Random Forest feature importance (top 20)")
    return _save(
        fig,
        "fig08_feature_importance.png",
        "Importance of the NND features in the trained Random Forest",
        index,
    )


def _method_comparison(comparison: dict, validation: dict, index: list[dict]) -> str:
    counts = comparison["counts"]
    keys = ["ml", "nnd", "sd"]
    short_labels = ["ML\n(Random Forest)", "NND\n(threshold)", "Stochastic\n(ETAS)"]
    background = [counts[key]["n_background"] for key in keys]
    triggered = [counts[key]["n_triggered"] for key in keys]

    fig, (axis_left, axis_right) = plt.subplots(1, 2, figsize=(12.0, 4.8))
    positions = np.arange(len(keys))
    axis_left.bar(positions, background, color=COLOR_BACKGROUND, label="background")
    axis_left.bar(positions, triggered, bottom=background, color=COLOR_TRIGGERED, label="triggered")
    axis_left.set_xticks(positions)
    axis_left.set_xticklabels(short_labels)
    axis_left.set_ylabel("Number of earthquakes")
    axis_left.set_title("Declustered populations")
    axis_left.legend()
    for position, total in zip(positions, np.array(background) + np.array(triggered)):
        axis_left.text(position, total, f"{int(total)}", ha="center", va="bottom", fontsize=8)

    poisson = validation["poisson_tests_real_catalogue"]
    ks_p = [poisson[key]["ks"]["p_value"] for key in keys]
    bz_p = [poisson[key]["brown_zhao"]["p_value"] for key in keys]
    width = 0.36
    axis_right.bar(positions - width / 2, ks_p, width, label="KS test", color=COLOR_ORIGINAL)
    axis_right.bar(positions + width / 2, bz_p, width, label="Brown-Zhao test", color=COLOR_ACCENT)
    axis_right.axhline(config.SIGNIFICANCE_LEVEL, color=COLOR_TRIGGERED, linestyle="--",
                       linewidth=1.3, label=f"alpha = {config.SIGNIFICANCE_LEVEL}")
    axis_right.set_yscale("log")
    axis_right.set_ylim(0.01, 1.0)
    axis_right.set_xticks(positions)
    axis_right.set_xticklabels(short_labels)
    axis_right.set_ylabel("p-value (log scale)")
    axis_right.set_title("Poisson tests of the background catalogue")
    axis_right.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    return _save(
        fig,
        "fig09_method_comparison.png",
        "Comparison of ML, NND and stochastic declustering: populations and Poisson tests",
        index,
    )


def _magnitude_time(classification: pd.DataFrame, index: list[dict]) -> str:
    times = pd.to_datetime(classification["time"])
    start = times.min()
    years = (times - start).dt.total_seconds() / (365.25 * 86400.0) + start.year

    fig, axis = plt.subplots(figsize=(10.0, 4.8))
    background = classification["ml_label"] == 0
    triggered = classification["ml_label"] == 1
    axis.scatter(years[background], classification.loc[background, "magnitude"], s=10,
                 color=COLOR_BACKGROUND, alpha=0.7, label="background")
    axis.scatter(years[triggered], classification.loc[triggered, "magnitude"], s=10,
                 color=COLOR_TRIGGERED, alpha=0.7, label="triggered")
    axis.set_xlabel("Year")
    axis.set_ylabel("Magnitude")
    axis.set_title("Magnitude against time (ML classification)")
    axis.legend()
    return _save(
        fig,
        "fig10_magnitude_time.png",
        "Magnitude-time diagram coloured by the ML background/triggered classification",
        index,
    )


def _eta_distribution(classification: pd.DataFrame, comparison: dict, index: list[dict]) -> str:
    threshold = comparison["nnd_threshold"]["threshold_log10_eta"]
    values = classification["log10_eta1"].to_numpy(dtype=float)

    fig, axis = plt.subplots(figsize=(8.0, 4.6))
    axis.hist(values[np.isfinite(values)], bins=80, color=COLOR_ORIGINAL, alpha=0.8)
    axis.axvline(threshold, color=COLOR_TRIGGERED, linestyle="--", linewidth=1.6,
                 label=f"NND threshold = {threshold:.2f}")
    axis.set_xlabel("log10(eta1)")
    axis.set_ylabel("Number of earthquakes")
    axis.set_title("Nearest-neighbour proximity distribution")
    axis.legend()
    return _save(
        fig,
        "fig11_nnd_eta_distribution.png",
        "Distribution of log10(eta1) with the two-component mixture threshold",
        index,
    )


def _gr_background_triggered(classification: pd.DataFrame, magnitude_result: dict,
                             index: list[dict]) -> str:
    bin_width = float(config.MAGNITUDE_BIN_WIDTH)
    mc = float(magnitude_result["reference_magnitude_m0"])
    background = classification.loc[classification["ml_label"] == 0, "magnitude"].to_numpy(dtype=float)
    triggered = classification.loc[classification["ml_label"] == 1, "magnitude"].to_numpy(dtype=float)

    edges = magnitude_bin_edges(np.concatenate([background, triggered]), bin_width)
    centres = 0.5 * (edges[:-1] + edges[1:])

    fig, axis = plt.subplots(figsize=(8.0, 5.0))
    for values, color, label in (
        (background, COLOR_BACKGROUND, "background"),
        (triggered, COLOR_TRIGGERED, "triggered"),
    ):
        if values.size < 20:
            continue
        counts = _cumulative_on_grid(values, edges)
        mask = (centres >= mc) & (counts > 0)
        fit = estimate_b_value(values, mc, bin_width)
        b_value = fit["b"]
        a_value = math.log10(values.size) + b_value * mc
        model_x = np.linspace(mc, centres.max(), 60)
        axis.semilogy(centres[mask], counts[mask], "o", color=color, markersize=4)
        axis.semilogy(model_x, 10.0 ** (a_value - b_value * model_x), "-", color=color,
                      label=f"{label}: b = {b_value:.2f} +/- {fit['b_uncertainty']:.2f}")
    axis.set_xlabel("Magnitude")
    axis.set_ylabel("Cumulative number of earthquakes (>= M)")
    axis.set_title("Gutenberg-Richter relation of the declustered populations")
    axis.legend()
    return _save(
        fig,
        "fig12_gr_background_vs_triggered.png",
        "Gutenberg-Richter fits for the background and triggered populations (ML)",
        index,
    )


def _etas_kernels(etas: dict, index: list[dict]) -> str:
    parameters = etas["parameters"]
    m0 = float(etas["reference_magnitude_m0"])
    A = float(parameters["A"])
    alpha = float(parameters["alpha"])
    c = float(parameters["c"])
    p = float(parameters["p"])
    D = float(parameters["D"])
    q = float(parameters["q"])
    gamma = float(parameters["gamma"])

    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.0))

    magnitudes = np.linspace(m0, m0 + 4.0, 100)
    axes[0].plot(magnitudes, A * np.exp(alpha * (magnitudes - m0)), color=COLOR_TRIGGERED)
    axes[0].set_yscale("log")
    axes[0].set_xlabel("Magnitude m")
    axes[0].set_ylabel("Expected children kappa(m)")
    axes[0].set_title("Productivity")

    times = np.logspace(-3, 3, 300)
    axes[1].loglog(times, ((p - 1.0) / c) * (1.0 + times / c) ** (-p), color=COLOR_BACKGROUND)
    axes[1].set_xlabel("Elapsed time (days)")
    axes[1].set_ylabel("Omori-Utsu kernel g(t)")
    axes[1].set_title(f"Temporal kernel (c = {c:.4g}, p = {p:.2f})")

    radius = np.linspace(0.01, 300.0, 400)
    for magnitude_offset, style in ((0.0, "-"), (1.0, "--"), (2.0, ":")):
        scale = D * math.exp(0.5 * gamma * magnitude_offset)
        kernel = ((q - 1.0) / (math.pi * scale**2)) * (1.0 + radius**2 / scale**2) ** (-q)
        axes[2].loglog(radius, kernel, style,
                       label=f"m - m0 = {magnitude_offset:.0f}")
    axes[2].set_xlabel("Epicentral distance (km)")
    axes[2].set_ylabel("Spatial kernel f(r)")
    axes[2].set_title(f"Spatial kernel (D = {D:.3g} km, q = {q:.2f})")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    return _save(
        fig,
        "fig13_etas_kernels.png",
        "Fitted ETAS productivity, Omori-Utsu and spatial kernels",
        index,
    )


# ---------------------------------------------------------------------------
# Menu entry point
# ---------------------------------------------------------------------------
def run_final_visualization() -> dict:
    """Menu option 11 - create every final presentation figure."""
    print_section("Module 9 - Final results and visualisation")
    config.ensure_directories()
    _configure_style()

    inputs = _load_inputs()
    classification = inputs["classification"]
    index: list[dict] = []

    background = classification[classification["ml_label"] == 0]
    triggered = classification[classification["ml_label"] == 1]

    _map_figure(
        classification, "Original earthquake catalogue", COLOR_ORIGINAL,
        "fig01_original_catalogue_map.png",
        "Map of all earthquakes in the cleaned catalogue",
        index,
    )
    _map_figure(
        background, "Background earthquakes (ML declustered)", COLOR_BACKGROUND,
        "fig02_background_map.png",
        "Map of the earthquakes classified as background",
        index,
    )
    _map_figure(
        triggered, "Triggered earthquakes (ML)", COLOR_TRIGGERED,
        "fig03_triggered_map.png",
        "Map of the earthquakes classified as triggered",
        index,
    )
    _annual_frequency(classification, index)
    _magnitude_frequency(classification, inputs["magnitude"], index)
    _model_performance(inputs["metrics"], index)
    _confusion_matrix(inputs["metrics"], index)
    _feature_importance(inputs["metrics"], index)
    _method_comparison(inputs["comparison"], inputs["validation"], index)
    _magnitude_time(classification, index)
    _eta_distribution(classification, inputs["comparison"], index)
    _gr_background_triggered(classification, inputs["magnitude"], index)
    _etas_kernels(inputs["etas"], index)

    save_json(config.RESULTS_DIR / "figure_index.json", {"figures": index})
    print(f"{len(index)} figures written to {config.FIGURES_DIR}:")
    for entry in index:
        print(f"  {entry['file']}")
    return {"figures": index}


if __name__ == "__main__":  # pragma: no cover
    run_final_visualization()
