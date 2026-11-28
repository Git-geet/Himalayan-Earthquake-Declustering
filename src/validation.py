"""Module 8 (part 2) - Validation of the declustering results.

Two independent kinds of validation are performed.

**1. Known-label validation.**  The 100 held-out synthetic catalogues carry the
true background/triggered labels produced by the simulation.  The Random
Forest, the threshold NND method and the ETAS stochastic declustering are all
scored on exactly the same events, so the accuracy, precision, recall, F1 and
confusion matrix are directly comparable.

**2. Poisson tests on the real declustered catalogue.**  A physically
meaningful declustering should leave a background catalogue that is
indistinguishable from a stationary Poisson process:

* Kolmogorov-Smirnov test on the rescaled times
  ``u_i = (t_i - t_min) / (t_max - t_min)`` (Shcherbakov & Kothari 2025, eq. 14),
* Brown-Zhao test (Brown & Zhao 2002; Luen & Stark 2012) with the statistic
  ``chi2_BZ = 4 * sum_k (Y_k - mean(Y))^2``, ``Y_k = sqrt(N_k + 3/8)``.

Neither test proves that every individual label is correct: they only check
whether the *aggregate* temporal behaviour is consistent with a Poisson
process.  A declusterer can pass both tests and still mislabel single events,
and the tests have low power for small catalogues.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import chi2, kstest

from . import config
from .declustering import load_classification, nnd_labels_from_eta, stochastic_labels
from .etas_model import background_probabilities_for_arrays
from .nnd_features import load_feature_file
from .random_forest_model import evaluate_predictions, load_trained_model
from .utils import (
    MissingPrerequisite,
    load_json,
    print_section,
    print_table,
    save_json,
)

METHOD_NAMES = {
    "ml": "Supervised ML (Random Forest)",
    "nnd": "Nearest-neighbour distance",
    "sd": "Stochastic declustering",
}


# ---------------------------------------------------------------------------
# Statistical tests
# ---------------------------------------------------------------------------
def ks_test_uniform_rescaled(times: np.ndarray, alpha: float = config.SIGNIFICANCE_LEVEL) -> dict:
    """Kolmogorov-Smirnov test of rescaled background times against Uniform(0, 1)."""
    values = np.sort(np.asarray(times, dtype=float))
    values = values[np.isfinite(values)]
    if values.size < 20 or values[-1] <= values[0]:
        return {
            "n_events": int(values.size),
            "statistic": float("nan"),
            "p_value": float("nan"),
            "reject_null": False,
            "note": "too few events for a meaningful test",
        }
    rescaled = (values - values[0]) / (values[-1] - values[0])
    result = kstest(rescaled, "uniform")
    return {
        "n_events": int(values.size),
        "statistic": float(result.statistic),
        "p_value": float(result.pvalue),
        "reject_null": bool(result.pvalue < alpha),
        "note": "null hypothesis: background times are a homogeneous Poisson process",
    }


def brown_zhao_test(
    times: np.ndarray,
    n_bins: int = config.BROWN_ZHAO_BINS,
    alpha: float = config.SIGNIFICANCE_LEVEL,
) -> dict:
    """Brown-Zhao test for a homogeneous Poisson process.

    The observation interval is split into ``n_bins`` equal segments with
    counts N_k.  Under the Poisson null, ``Y_k = sqrt(N_k + 3/8)`` is
    approximately normal with unit variance, so
    ``chi2_BZ = 4 * sum (Y_k - mean(Y))^2`` follows a chi-square distribution
    with ``n_bins - 1`` degrees of freedom.
    """
    values = np.sort(np.asarray(times, dtype=float))
    values = values[np.isfinite(values)]
    if values.size < 2 * n_bins or values[-1] <= values[0]:
        return {
            "n_events": int(values.size),
            "statistic": float("nan"),
            "p_value": float("nan"),
            "degrees_of_freedom": int(n_bins - 1),
            "reject_null": False,
            "note": "too few background events for the requested number of bins",
        }

    edges = np.linspace(values[0], values[-1], n_bins + 1)
    counts, _ = np.histogram(values, bins=edges)
    y = np.sqrt(counts + 3.0 / 8.0)
    statistic = float(4.0 * np.sum((y - y.mean()) ** 2))
    degrees_of_freedom = n_bins - 1
    p_value = float(chi2.sf(statistic, degrees_of_freedom))

    return {
        "n_events": int(values.size),
        "n_bins": int(n_bins),
        "statistic": statistic,
        "degrees_of_freedom": int(degrees_of_freedom),
        "p_value": p_value,
        "reject_null": bool(p_value < alpha),
        "note": "null hypothesis: background times are a homogeneous Poisson process",
    }


# ---------------------------------------------------------------------------
# Helper: per-catalogue accuracy
# ---------------------------------------------------------------------------
def _per_catalogue_accuracy(
    catalogue_ids: np.ndarray, y_true: np.ndarray, y_pred: np.ndarray
) -> dict:
    scores = []
    for catalogue_id in np.unique(catalogue_ids):
        mask = catalogue_ids == catalogue_id
        scores.append(float(np.mean(y_true[mask] == y_pred[mask])))
    scores = np.asarray(scores)
    return {
        "n_catalogues": int(scores.size),
        "mean_accuracy": float(scores.mean()),
        "std_accuracy": float(scores.std(ddof=1)) if scores.size > 1 else 0.0,
        "min_accuracy": float(scores.min()),
        "max_accuracy": float(scores.max()),
    }


def _stochastic_labels_per_catalogue(
    test: dict,
    m0: float,
    b_value: float,
    parameters: dict,
    seed: int,
) -> np.ndarray:
    """ETAS background probabilities and random thinning for each test catalogue."""
    catalogue_ids = np.asarray(test["catalogue_id"], dtype=int)
    labels = np.full(catalogue_ids.size, -1, dtype=int)
    rng = np.random.default_rng(seed)

    for catalogue_id in np.unique(catalogue_ids):
        mask = catalogue_ids == catalogue_id
        probabilities = background_probabilities_for_arrays(
            times_days=np.asarray(test["time"][mask], dtype=float),
            latitude=np.asarray(test["latitude"][mask], dtype=float),
            longitude=np.asarray(test["longitude"][mask], dtype=float),
            magnitude=np.asarray(test["magnitude"][mask], dtype=float),
            m0=m0,
            b_value=b_value,
            parameters=parameters,
        )
        uniforms = rng.random(int(mask.sum()))
        labels[mask] = np.where(uniforms < probabilities, 0, 1)
    return labels


# ---------------------------------------------------------------------------
# Menu entry point
# ---------------------------------------------------------------------------
def run_validation() -> dict:
    """Menu option 10 - validate the classifier and the declustered catalogues."""
    print_section("Module 8 - Validation")

    comparison_path = config.COMPARISON_DIR / "comparison_summary.json"
    if not comparison_path.exists():
        raise MissingPrerequisite(
            "The comparison results were not found.\n"
            "Run menu option 9 (Compare declustering methods) first."
        )
    comparison = load_json(comparison_path)
    magnitude_result = load_json(config.RESULTS_DIR / "magnitude_analysis.json")
    etas_payload = load_json(config.RESULTS_DIR / "etas_parameters.json")

    m0 = float(magnitude_result["reference_magnitude_m0"])
    b_value = float(magnitude_result["b_value"])
    threshold = float(comparison["nnd_threshold"]["threshold_log10_eta"])

    model, _ = load_trained_model()
    test = load_feature_file("test")

    X_test = np.asarray(test["X"], dtype=float)
    y_test = np.asarray(test["y"], dtype=int)
    catalogue_ids = np.asarray(test["catalogue_id"], dtype=int)
    log_eta1 = np.asarray(test["log_eta1"], dtype=float)

    # ---------------- known-label evaluation ---------------------------------
    print("Scoring the three methods on the held-out synthetic catalogues...")
    ml_probabilities = model.predict_proba(X_test)[:, 1]
    predictions = {
        "ml": (ml_probabilities >= 0.5).astype(int),
        "nnd": nnd_labels_from_eta(log_eta1, threshold),
        "sd": _stochastic_labels_per_catalogue(
            test, m0, b_value, etas_payload["parameters"], seed=config.RANDOM_SEED + 11
        ),
    }

    synthetic_results = {}
    for key, labels in predictions.items():
        metrics = evaluate_predictions(y_test, labels)
        metrics["per_catalogue"] = _per_catalogue_accuracy(catalogue_ids, y_test, labels)
        synthetic_results[key] = metrics

    # ---------------- Poisson tests on the real catalogue ---------------------
    print("Running the KS and Brown-Zhao tests on the real background catalogues...")
    classification = load_classification()
    nnd_results = pd.read_csv(config.COMPARISON_DIR / "nnd_results.csv")
    sd_results = pd.read_csv(config.COMPARISON_DIR / "sd_results.csv")

    real_labels = {
        "ml": classification["ml_label"].to_numpy(dtype=int),
        "nnd": nnd_results["nnd_label"].to_numpy(dtype=int),
        "sd": sd_results["sd_label"].to_numpy(dtype=int),
    }
    times = classification["days_since_start"].to_numpy(dtype=float)

    poisson_results = {}
    for key, labels in real_labels.items():
        valid = labels >= 0
        background_times = times[valid & (labels == 0)]
        poisson_results[key] = {
            "n_background": int(background_times.size),
            "ks": ks_test_uniform_rescaled(background_times),
            "brown_zhao": brown_zhao_test(background_times),
        }

    summary = {
        "synthetic_test": {
            "n_catalogues": int(len(np.unique(catalogue_ids))),
            "n_events": int(len(y_test)),
            "methods": synthetic_results,
        },
        "poisson_tests_real_catalogue": poisson_results,
        "significance_level": float(config.SIGNIFICANCE_LEVEL),
        "test_definitions": {
            "ks": (
                "Kolmogorov-Smirnov test of rescaled background times u_i = "
                "(t_i - t_min)/(t_max - t_min) against Uniform(0,1)"
            ),
            "brown_zhao": (
                "Brown-Zhao statistic 4*sum(Y_k - mean(Y))^2 with Y_k = sqrt(N_k + 3/8), "
                "chi-square distribution with n_bins - 1 degrees of freedom"
            ),
        },
        "limitations": [
            "Both Poisson tests operate on the aggregate temporal distribution, not on "
            "individual labels; passing them does not prove that every event is classified correctly.",
            "The tests have low power for catalogues of a few thousand events.",
            "Rescaling with the minimum and maximum background time is itself sensitive to "
            "the largest gaps in the background catalogue.",
            "The synthetic test labels are only as realistic as the fitted ETAS model; model "
            "error propagates into the measured accuracy.",
            "Stochastic declustering is random: a different seed gives different labels and "
            "slightly different scores.",
        ],
    }
    save_json(config.RESULTS_DIR / "validation_summary.json", summary)

    print()
    print("Known-label performance on the synthetic test catalogues:")
    print_table(
        ["method", "accuracy", "precision", "recall", "F1", "background acc."],
        [
            (
                METHOD_NAMES[key],
                synthetic_results[key]["accuracy"],
                synthetic_results[key]["precision"],
                synthetic_results[key]["recall"],
                synthetic_results[key]["f1"],
                synthetic_results[key]["background_accuracy"],
            )
            for key in ("ml", "nnd", "sd")
        ],
    )
    print()
    print("Per-catalogue accuracy (mean +/- std over 100 catalogues):")
    print_table(
        ["method", "mean accuracy", "std"],
        [
            (METHOD_NAMES[key], synthetic_results[key]["per_catalogue"]["mean_accuracy"],
             synthetic_results[key]["per_catalogue"]["std_accuracy"])
            for key in ("ml", "nnd", "sd")
        ],
    )
    print()
    print("Poisson tests on the real declustered catalogues:")
    print_table(
        ["method", "background", "KS p-value", "BZ p-value", "Poisson at 5%?"],
        [
            (
                METHOD_NAMES[key],
                poisson_results[key]["n_background"],
                poisson_results[key]["ks"]["p_value"],
                poisson_results[key]["brown_zhao"]["p_value"],
                "not rejected"
                if not (
                    poisson_results[key]["ks"]["reject_null"]
                    or poisson_results[key]["brown_zhao"]["reject_null"]
                )
                else "rejected",
            )
            for key in ("ml", "nnd", "sd")
        ],
    )
    print()
    print("NOTE: passing these tests does not prove that every label is correct.")
    print(f"Validation summary saved to : {config.RESULTS_DIR / 'validation_summary.json'}")
    return summary


if __name__ == "__main__":  # pragma: no cover
    run_validation()
