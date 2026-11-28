"""Module 8 (part 1) - Comparison of the three declustering methods.

The same real catalogue is declustered with

1. the supervised Random Forest (``ML``),
2. threshold-based nearest-neighbour distance declustering (``NND``),
3. ETAS stochastic declustering with random thinning (``SD``).

The module reports how many events each method keeps as background, how much
the three partitions agree (raw agreement and Cohen's kappa), and the
Gutenberg-Richter b-value of the background and triggered subsets.  The
b-values are a classical sanity check: an over-aggressive threshold method
tends to create an artificial contrast between the two populations
(Shcherbakov & Kothari 2025, Table 4).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score

from . import config
from .data_preprocessing import load_processed_catalogue
from .declustering import (
    estimate_nnd_threshold,
    load_classification,
    nnd_labels_from_eta,
    stochastic_labels,
)
from .etas_model import background_probabilities_for_catalogue
from .magnitude_analysis import estimate_b_value
from .nnd_features import load_feature_file
from .utils import MissingPrerequisite, load_json, print_section, print_table, save_json

METHOD_NAMES = {
    "ml": "Supervised ML (Random Forest)",
    "nnd": "Nearest-neighbour distance (threshold)",
    "sd": "Stochastic declustering (ETAS)",
}


def _b_value_for_subset(magnitudes: np.ndarray, mask: np.ndarray, mc: float, bin_width: float) -> dict:
    selected = magnitudes[mask]
    if selected.size < 20:
        return {"b": float("nan"), "b_uncertainty": float("nan"), "n": int(selected.size)}
    return estimate_b_value(selected, mc, bin_width)


def _agreement(labels_a: np.ndarray, labels_b: np.ndarray) -> dict:
    valid = (labels_a >= 0) & (labels_b >= 0)
    a, b = labels_a[valid], labels_b[valid]
    if a.size == 0:
        return {"agreement_percent": float("nan"), "cohens_kappa": float("nan")}
    background_a = a == 0
    background_b = b == 0
    union = np.sum(background_a | background_b)
    return {
        "agreement_percent": float(100.0 * np.mean(a == b)),
        "cohens_kappa": float(cohen_kappa_score(a, b)),
        "background_jaccard": float(np.sum(background_a & background_b) / union) if union else float("nan"),
        "n_compared": int(valid.sum()),
    }


def run_comparison() -> dict:
    """Menu option 9 - compare ML, NND and stochastic declustering."""
    print_section("Module 8 - Comparison of declustering methods")

    magnitude_path = config.RESULTS_DIR / "magnitude_analysis.json"
    etas_path = config.RESULTS_DIR / "etas_parameters.json"
    if not magnitude_path.exists():
        raise MissingPrerequisite("Run menu option 3 (magnitude analysis) first.")
    if not etas_path.exists():
        raise MissingPrerequisite("Run menu option 4 (ETAS fit) first.")

    magnitude_result = load_json(magnitude_path)
    etas_payload = load_json(etas_path)
    m0 = float(magnitude_result["reference_magnitude_m0"])
    bin_width = float(config.MAGNITUDE_BIN_WIDTH)

    catalogue = load_processed_catalogue()
    classification = load_classification()
    features = load_feature_file("real")
    log_eta1 = np.asarray(features["log_eta1"], dtype=float)

    # ---------------- method 1: supervised machine learning -------------------
    ml_labels = classification["ml_label"].to_numpy(dtype=int)

    # ---------------- method 2: threshold NND declustering --------------------
    threshold_info = estimate_nnd_threshold(log_eta1)
    nnd_labels = nnd_labels_from_eta(log_eta1, threshold_info["threshold_log10_eta"])

    # ---------------- method 3: ETAS stochastic declustering ------------------
    background_probability = background_probabilities_for_catalogue(
        catalogue, magnitude_result, etas_payload
    )
    sd_labels = stochastic_labels(background_probability)

    # ---------------- save per-method catalogues ------------------------------
    config.COMPARISON_DIR.mkdir(parents=True, exist_ok=True)
    common = {
        "event_id": catalogue["event_id"].to_numpy(),
        "time": catalogue["time"].astype(str).to_numpy(),
        "days_since_start": catalogue["days_since_start"].to_numpy(),
        "latitude": catalogue["latitude"].to_numpy(),
        "longitude": catalogue["longitude"].to_numpy(),
        "magnitude": catalogue["magnitude"].to_numpy(),
    }

    nnd_frame = pd.DataFrame({**common, "log10_eta1": log_eta1, "nnd_label": nnd_labels})
    nnd_frame["nnd_class"] = np.where(nnd_labels == 1, "triggered", "background")
    nnd_frame.to_csv(config.COMPARISON_DIR / "nnd_results.csv", index=False)

    sd_frame = pd.DataFrame(
        {
            **common,
            "etas_background_probability": background_probability,
            "sd_label": sd_labels,
        }
    )
    sd_frame["sd_class"] = np.where(sd_labels == 1, "triggered", "background")
    sd_frame.to_csv(config.COMPARISON_DIR / "sd_results.csv", index=False)

    # ---------------- summary statistics --------------------------------------
    magnitudes = catalogue["magnitude"].to_numpy(dtype=float)
    methods = {"ml": ml_labels, "nnd": nnd_labels, "sd": sd_labels}

    summary: dict = {
        "methods": METHOD_NAMES,
        "n_events": int(len(catalogue)),
        "reference_magnitude_m0": m0,
        "nnd_threshold": threshold_info,
        "counts": {},
        "b_values": {},
        "agreement": {},
    }

    for key, labels in methods.items():
        valid = labels >= 0
        n_background = int(np.sum(labels == 0))
        n_triggered = int(np.sum(labels == 1))
        n_classified = int(valid.sum())
        summary["counts"][key] = {
            "n_background": n_background,
            "n_triggered": n_triggered,
            "n_classified": n_classified,
            "background_percent": float(100.0 * n_background / max(n_classified, 1)),
            "triggered_percent": float(100.0 * n_triggered / max(n_classified, 1)),
        }
        summary["b_values"][key] = {
            "all": _b_value_for_subset(magnitudes, valid, m0, bin_width),
            "background": _b_value_for_subset(magnitudes, labels == 0, m0, bin_width),
            "triggered": _b_value_for_subset(magnitudes, labels == 1, m0, bin_width),
        }

    for first, second in (("ml", "nnd"), ("ml", "sd"), ("nnd", "sd")):
        summary["agreement"][f"{first}_vs_{second}"] = _agreement(methods[first], methods[second])

    summary["notes"] = [
        "The NND background/triggered split depends on the estimated threshold, which is "
        "itself data driven (Gaussian mixture saddle point).",
        "Stochastic declustering is a random thinning; a different random seed changes the "
        "individual labels although the expected counts stay the same.",
        "b-values are computed with the maximum-likelihood estimator at m0 and are only "
        "indicative because each subset is much smaller than the full catalogue.",
    ]
    save_json(config.COMPARISON_DIR / "comparison_summary.json", summary)

    print(f"NND threshold (log10 eta) : {threshold_info['threshold_log10_eta']:.3f}")
    print(
        "  mixture component means : "
        f"{threshold_info['component_means'][0]:.2f} (clustered) and "
        f"{threshold_info['component_means'][1]:.2f} (background)"
    )
    print()
    print_table(
        ["method", "background", "triggered", "background %", "b (background)", "b (triggered)"],
        [
            (
                METHOD_NAMES[key],
                summary["counts"][key]["n_background"],
                summary["counts"][key]["n_triggered"],
                f"{summary['counts'][key]['background_percent']:.1f}",
                summary["b_values"][key]["background"]["b"],
                summary["b_values"][key]["triggered"]["b"],
            )
            for key in ("ml", "nnd", "sd")
        ],
    )
    print()
    for pair, stats in summary["agreement"].items():
        print(
            f"Agreement {pair:8s}: {stats['agreement_percent']:.1f} % of events, "
            f"kappa = {stats['cohens_kappa']:.3f}"
        )
    print()
    print(f"Comparison results saved to : {config.COMPARISON_DIR}")
    return summary


if __name__ == "__main__":  # pragma: no cover
    run_comparison()
