"""Module 7 - Classification of the real earthquake catalogue.

The trained Random Forest is applied to the NND features of the Himalayan
catalogue.  Every event receives

* ``ml_label``  : 0 = background, 1 = triggered, -1 = below the reference
  magnitude (outside the range where the ETAS model was fitted),
* the predicted probability of belonging to each class.

The module also contains the two benchmark labellers used for the comparison
(threshold-based NND declustering and ETAS stochastic declustering), so that
exactly the same rules are applied to the real and to the synthetic test
catalogues.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.mixture import GaussianMixture

from . import config
from .data_preprocessing import load_processed_catalogue
from .nnd_features import load_feature_file
from .random_forest_model import load_trained_model
from .utils import (
    MissingPrerequisite,
    load_json,
    print_section,
    print_table,
    save_json,
)

CLASS_NAMES = {0: "background", 1: "triggered", -1: "not classified"}


# ---------------------------------------------------------------------------
# Nearest-neighbour distance threshold (bimodal log10 eta distribution)
# ---------------------------------------------------------------------------
def estimate_nnd_threshold(log_eta1: np.ndarray, seed: int = config.RANDOM_SEED) -> dict:
    """Fit a two-component Gaussian mixture to log10(eta_1) and take its saddle.

    This reproduces the classical NND declustering rule (Zaliapin & Ben-Zion;
    Baiesi & Paczuski): events with a small proximity value belong to the
    clustered mode, events with a large value to the background mode.  The
    threshold is the minimum of the fitted mixture density between the two
    modes.
    """
    values = np.asarray(log_eta1, dtype=float)
    values = values[np.isfinite(values)]
    if values.size < 100:
        raise ValueError("At least 100 finite log10(eta1) values are required for the NND threshold.")

    mixture = GaussianMixture(
        n_components=2,
        covariance_type="full",
        random_state=seed,
        n_init=10,
        reg_covar=1.0e-6,
    )
    mixture.fit(values.reshape(-1, 1))

    means = mixture.means_.ravel()
    variances = mixture.covariances_.ravel()
    weights = mixture.weights_
    order = np.argsort(means)
    low_mean, high_mean = float(means[order[0]]), float(means[order[1]])

    if high_mean - low_mean < 1.0e-3:
        raise ValueError(
            "The log10(eta1) distribution is not bimodal enough to define an NND threshold."
        )

    grid = np.linspace(low_mean, high_mean, 500).reshape(-1, 1)
    density = np.exp(mixture.score_samples(grid))
    threshold = float(grid[int(np.argmin(density)), 0])

    return {
        "threshold_log10_eta": threshold,
        "component_means": [low_mean, high_mean],
        "component_weights": [float(weights[order[0]]), float(weights[order[1]])],
        "component_variances": [float(variances[order[0]]), float(variances[order[1]])],
        "separation": float(high_mean - low_mean),
        "method": (
            "two-component Gaussian mixture on log10(eta1); threshold = minimum of the "
            "mixture density between the two component means (saddle point)"
        ),
        "rule": "triggered if log10(eta1) <= threshold, background otherwise",
    }


def nnd_labels_from_eta(log_eta1: np.ndarray, threshold: float) -> np.ndarray:
    """Threshold NND declustering: small eta means clustered/triggered."""
    values = np.asarray(log_eta1, dtype=float)
    labels = (values <= threshold).astype(int)
    labels[~np.isfinite(values)] = -1
    return labels


def stochastic_labels(
    background_probability: np.ndarray, seed: int = config.RANDOM_SEED
) -> np.ndarray:
    """ETAS stochastic declustering by random thinning (Zhuang et al. 2002).

    An event is labelled background when ``U < phi`` with ``U ~ Uniform(0, 1)``
    and ``phi`` the ETAS background probability of that event.
    """
    probabilities = np.asarray(background_probability, dtype=float)
    rng = np.random.default_rng(seed)
    uniforms = rng.random(probabilities.size)
    labels = np.where(uniforms < probabilities, 0, 1).astype(int)
    labels[~np.isfinite(probabilities)] = -1
    return labels


# ---------------------------------------------------------------------------
# Menu entry point
# ---------------------------------------------------------------------------
def run_classification() -> dict:
    """Menu option 8 - classify the real catalogue and save the declustered one."""
    print_section("Module 7 - Classification of the real earthquake catalogue")

    magnitude_path = config.RESULTS_DIR / "magnitude_analysis.json"
    if not magnitude_path.exists():
        raise MissingPrerequisite("Run menu option 3 (magnitude analysis) first.")
    magnitude_result = load_json(magnitude_path)
    m0 = float(magnitude_result["reference_magnitude_m0"])

    catalogue = load_processed_catalogue()
    features = load_feature_file("real")
    model, feature_names = load_trained_model()

    X = np.asarray(features["X"], dtype=float)
    if X.shape[1] != len(feature_names):
        raise ValueError(
            f"The real-catalogue feature matrix has {X.shape[1]} columns but the model "
            f"expects {len(feature_names)}.  Re-run menu options 6 and 7."
        )

    probabilities = model.predict_proba(X)[:, 1]           # P(triggered)
    predictions = (probabilities >= 0.5).astype(int)

    magnitude_array = catalogue["magnitude"].to_numpy(dtype=float)
    inside_range = magnitude_array >= m0 - 1e-9
    labels = np.where(inside_range, predictions, -1)

    result = pd.DataFrame(
        {
            "event_id": catalogue["event_id"].to_numpy(),
            "time": catalogue["time"].astype(str).to_numpy(),
            "days_since_start": catalogue["days_since_start"].to_numpy(),
            "latitude": catalogue["latitude"].to_numpy(),
            "longitude": catalogue["longitude"].to_numpy(),
            "magnitude": magnitude_array,
            "log10_eta1": features["log_eta1"],
            "ml_probability_triggered": probabilities,
            "ml_probability_background": 1.0 - probabilities,
            "ml_label": labels,
            "ml_class": [CLASS_NAMES[int(label)] for label in labels],
            "inside_model_range": inside_range,
        }
    )

    config.CLASSIFICATION_DIR.mkdir(parents=True, exist_ok=True)
    classification_path = config.CLASSIFICATION_DIR / "real_classification.csv"
    result.to_csv(classification_path, index=False)

    background = result[result["ml_label"] == 0].copy()
    triggered = result[result["ml_label"] == 1].copy()
    declustered_path = config.CLASSIFICATION_DIR / "declustered_catalogue.csv"
    background.drop(columns=["ml_class"]).to_csv(declustered_path, index=False)

    n_classified = int((labels >= 0).sum())
    counts = {
        "n_total_events": int(len(result)),
        "n_classified_events": n_classified,
        "n_background": int(len(background)),
        "n_triggered": int(len(triggered)),
        "n_below_reference_magnitude": int((labels == -1).sum()),
        "background_percent": float(100.0 * len(background) / max(n_classified, 1)),
        "triggered_percent": float(100.0 * len(triggered) / max(n_classified, 1)),
        "reference_magnitude_m0": m0,
        "classification_rule": "Random Forest probability of 'triggered' >= 0.5",
        "classifier": "models/random_forest_model.joblib",
    }
    save_json(config.CLASSIFICATION_DIR / "class_counts.json", counts)

    print(f"Events in the cleaned catalogue : {len(result)}")
    print(f"Reference magnitude m0          : {m0:.2f}")
    if counts["n_below_reference_magnitude"]:
        print(
            f"WARNING: {counts['n_below_reference_magnitude']} events are below m0 and were "
            "not classified (the ETAS model is not defined there)."
        )
    print()
    print_table(
        ["class", "events", "percent of classified"],
        [
            ("background", counts["n_background"], f"{counts['background_percent']:.2f} %"),
            ("triggered", counts["n_triggered"], f"{counts['triggered_percent']:.2f} %"),
        ],
    )
    print()
    print(f"Full classification saved to   : {classification_path}")
    print(f"Declustered catalogue saved to : {declustered_path}")
    return counts


def load_classification() -> pd.DataFrame:
    """Load the saved real-catalogue classification."""
    path = config.CLASSIFICATION_DIR / "real_classification.csv"
    if not path.exists():
        raise MissingPrerequisite(
            "No real-catalogue classification was found.\n"
            "Run menu option 8 (Classify real earthquake catalogue) first."
        )
    return pd.read_csv(path)


def ml_labels_for_matrix(model, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Predict class labels and triggered-probabilities for a feature matrix."""
    probabilities = model.predict_proba(np.asarray(X, dtype=float))[:, 1]
    return (probabilities >= 0.5).astype(int), probabilities


if __name__ == "__main__":  # pragma: no cover
    run_classification()
