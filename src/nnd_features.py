"""Module 5 - Nearest-neighbour distance (NND) features.

The proximity measure between a later event *j* and an earlier event *i* is
(Shcherbakov & Kothari 2025, equation 1; Baiesi & Paczuski 2004)::

    eta_ij = t_ij * r_ij^df * 10^(-w * b * m_i)

with

* ``t_ij = t_j - t_i > 0`` the time difference in days,
* ``r_ij`` the **two-dimensional epicentral** distance in km (depth is not used),
* ``df`` the spatial fractal (correlation) dimension,
* ``b`` the Gutenberg-Richter b-value,
* ``m_i`` the magnitude of the earlier (parent) event,
* ``w = 0.5`` following the paper.  Setting ``w = 1`` gives the classical
  ``10^(-b m_i)`` form quoted in many textbooks.

The measure factorises as ``eta = T * R`` with

    T_ij = t_ij * 10^(-w b m_i),   R_ij = r_ij^df * 10^(-w b m_i).

For every event the 1st to 10th nearest neighbours (in increasing eta) are
found and the following predictors are stored, exactly as in the MATLAB
function ``write_feature_catalog.m``:

    log10(eta1) log10(T1) log10(R1) ... log10(eta10) log10(T10) log10(R10) dMag

``dMag`` is the magnitude difference between the nearest neighbour (parent)
and the event itself.  Absolute time and location are *not* used as predictors.
"""

from __future__ import annotations

import math
import time

import numpy as np

from . import config
from .data_preprocessing import load_processed_catalogue
from .synthetic_catalogue import load_synthetic_catalogues, split_flat_catalogue
from .utils import (
    MissingPrerequisite,
    format_seconds,
    haversine_matrix,
    haversine_to_point,
    load_json,
    print_section,
    print_table,
    save_json,
)

EARTH_RADIUS_KM = 6371.0088
LOG_EPS = 1.0e-300


# ---------------------------------------------------------------------------
# Fractal (correlation) dimension of the epicentre distribution
# ---------------------------------------------------------------------------
def estimate_fractal_dimension(
    latitude: np.ndarray,
    longitude: np.ndarray,
    r_min: float = config.FRACTAL_RANGE_KM[0],
    r_max: float = config.FRACTAL_RANGE_KM[1],
    n_bins: int = 16,
) -> dict:
    """Estimate the two-point correlation dimension ``df`` of the epicentres.

    C(r) = (number of pairs closer than r) / (all pairs) scales as r^df for a
    fractal epicentre distribution.  ``df`` is the slope of log10 C(r) against
    log10 r inside ``[r_min, r_max]``.
    """
    latitude = np.asarray(latitude, dtype=float)
    longitude = np.asarray(longitude, dtype=float)
    n = latitude.size
    if n < 50:
        raise ValueError("At least 50 events are needed to estimate the fractal dimension.")

    distances = haversine_matrix(latitude, longitude)
    upper = distances[np.triu_indices(n, k=1)]
    upper = upper[upper > 0.0]
    if upper.size < 100:
        raise ValueError("Too few distinct epicentre pairs to estimate the fractal dimension.")

    edges = np.logspace(math.log10(r_min), math.log10(r_max), n_bins + 1)
    counts, _ = np.histogram(upper, bins=np.concatenate(([0.0], edges)))
    cumulative = np.cumsum(counts)[1:] / float(upper.size)   # C(r) at each edge
    centres = np.sqrt(edges[:-1] * edges[1:])

    usable = (cumulative > 0.0) & (cumulative < 1.0)
    if usable.sum() < 4:
        raise ValueError(
            "The correlation integral does not cover enough distance decades.\n"
            f"Please adjust FRACTAL_RANGE_KM (currently {r_min}-{r_max} km)."
        )

    x = np.log10(centres[usable])
    y = np.log10(cumulative[usable])
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")

    return {
        "df": float(slope),
        "r_squared": float(r_squared),
        "range_km": [float(r_min), float(r_max)],
        "n_pairs": int(upper.size),
        "method": "two-point correlation integral C(r) ~ r^df (least squares in log-log space)",
    }


# ---------------------------------------------------------------------------
# NND features for one catalogue
# ---------------------------------------------------------------------------
def compute_nnd_features(
    times_days: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    magnitude: np.ndarray,
    b_value: float,
    df: float,
    k: int = config.N_NND,
    w: float = config.NND_WEIGHT_W,
    r_min: float = config.NND_R_MIN_KM,
    r_max: float = config.NND_R_MAX_KM,
) -> dict:
    """Compute the NND features for every event of one catalogue.

    Returns a dictionary with ``log_eta``, ``log_T``, ``log_R`` (each n x k),
    ``d_mag`` (n,), ``parent_index`` (n,) and ``n_valid`` (n,).
    Events with fewer than ``k`` neighbours have their feature row padded with
    the farthest available neighbour (flagged in ``full_history``).
    """
    times_days = np.asarray(times_days, dtype=float)
    latitude = np.asarray(latitude, dtype=float)
    longitude = np.asarray(longitude, dtype=float)
    magnitude = np.asarray(magnitude, dtype=float)
    n = times_days.size

    log_eta = np.full((n, k), np.nan)
    log_T = np.full((n, k), np.nan)
    log_R = np.full((n, k), np.nan)
    d_mag = np.full(n, np.nan)
    parent_index = np.full(n, -1, dtype=int)
    n_valid = np.zeros(n, dtype=int)

    magnitude_factor_cache: dict[float, float] = {}

    def mag_factor(m: float) -> float:
        value = magnitude_factor_cache.get(m)
        if value is None:
            value = 10.0 ** (-w * b_value * m)
            magnitude_factor_cache[m] = value
        return value

    for j in range(1, n):
        dt = times_days[j] - times_days[:j]
        distance = haversine_to_point(latitude[j], longitude[j], latitude[:j], longitude[:j])
        valid = (dt > 0.0) & (distance >= r_min) & (distance <= r_max)
        n_valid[j] = int(valid.sum())
        if not valid.any():
            continue

        parent = np.nonzero(valid)[0]
        factors = np.array([mag_factor(float(magnitude[i])) for i in parent])
        eta = dt[parent] * distance[parent] ** df * factors

        take = min(k, parent.size)
        order = np.argsort(eta, kind="stable")[:take]
        selected = parent[order]
        selected_eta = eta[order]
        selected_T = dt[selected] * factors[order]
        selected_R = distance[selected] ** df * factors[order]

        log_eta[j, :take] = np.log10(np.maximum(selected_eta, LOG_EPS))
        log_T[j, :take] = np.log10(np.maximum(selected_T, LOG_EPS))
        log_R[j, :take] = np.log10(np.maximum(selected_R, LOG_EPS))
        if take < k:  # pad with the farthest available neighbour
            log_eta[j, take:] = log_eta[j, take - 1]
            log_T[j, take:] = log_T[j, take - 1]
            log_R[j, take:] = log_R[j, take - 1]

        d_mag[j] = magnitude[selected[0]] - magnitude[j]
        parent_index[j] = int(selected[0])

    # The very first event has no earlier earthquake: copy the first usable row.
    if n > 1 and np.isnan(log_eta[0, 0]):
        log_eta[0] = log_eta[1]
        log_T[0] = log_T[1]
        log_R[0] = log_R[1]
        d_mag[0] = 0.0
        parent_index[0] = 0

    return {
        "log_eta": log_eta,
        "log_T": log_T,
        "log_R": log_R,
        "d_mag": d_mag,
        "parent_index": parent_index,
        "n_valid": n_valid,
        "full_history": n_valid >= k,
    }


def feature_names(k: int = config.N_NND) -> list[str]:
    """Column names in the interleaved order used by the MATLAB code."""
    names: list[str] = []
    for order in range(1, k + 1):
        names.extend([f"log10_eta{order}", f"log10_T{order}", f"log10_R{order}"])
    names.append("dMag")
    return names


def features_to_matrix(features: dict, k: int = config.N_NND) -> np.ndarray:
    """Stack the per-event feature dictionary into an (n, 3k + 1) matrix."""
    n = features["log_eta"].shape[0]
    matrix = np.empty((n, 3 * k + 1), dtype=float)
    column = 0
    for order in range(k):
        matrix[:, column] = features["log_eta"][:, order]
        matrix[:, column + 1] = features["log_T"][:, order]
        matrix[:, column + 2] = features["log_R"][:, order]
        column += 3
    matrix[:, column] = features["d_mag"]
    return matrix


# ---------------------------------------------------------------------------
# Menu entry point
# ---------------------------------------------------------------------------
def run_feature_extraction() -> dict:
    """Menu option 6 - compute NND features for synthetic and real catalogues."""
    print_section("Module 5 - Nearest-neighbour distance features")

    magnitude_path = config.RESULTS_DIR / "magnitude_analysis.json"
    etas_path = config.RESULTS_DIR / "etas_parameters.json"
    if not magnitude_path.exists():
        raise MissingPrerequisite("Run menu option 3 (magnitude analysis) first.")
    if not etas_path.exists():
        raise MissingPrerequisite("Run menu option 4 (ETAS fit) first.")

    magnitude_result = load_json(magnitude_path)
    b_value = float(magnitude_result["b_value"])
    m0 = float(magnitude_result["reference_magnitude_m0"])

    catalogue = load_processed_catalogue()
    flat = load_synthetic_catalogues()

    print("Estimating the fractal dimension of the epicentre distribution...")
    fractal = estimate_fractal_dimension(
        catalogue["latitude"].to_numpy(dtype=float),
        catalogue["longitude"].to_numpy(dtype=float),
    )
    df = fractal["df"]
    if not (0.2 <= df <= 2.5):
        print(
            f"WARNING: the estimated fractal dimension df = {df:.3f} is outside the usual "
            "range (1.2-1.6 for 2-D epicentres).  The raw estimate is kept but should be "
            "interpreted with care."
        )
    print(f"Fractal dimension df = {df:.3f} (R^2 = {fractal['r_squared']:.3f})")

    nnd_parameters = {
        "b_value": b_value,
        "b_value_source": "results/magnitude_analysis.json",
        "df": df,
        "df_details": fractal,
        "w": float(config.NND_WEIGHT_W),
        "n_neighbours": int(config.N_NND),
        "r_min_km": float(config.NND_R_MIN_KM),
        "r_max_km": float(config.NND_R_MAX_KM),
        "feature_names": feature_names(),
        "eta_definition": "eta_ij = t_ij * r_ij^df * 10^(-w * b * m_i),  t_ij > 0",
        "distance": "2-D epicentral great-circle distance (depth not used)",
        "reference_magnitude_m0": m0,
    }
    save_json(config.FEATURES_DIR / "nnd_parameters.json", nnd_parameters)

    started = time.time()

    # ---------------- real catalogue -------------------------------------------
    real_features = compute_nnd_features(
        catalogue["days_since_start"].to_numpy(dtype=float),
        catalogue["latitude"].to_numpy(dtype=float),
        catalogue["longitude"].to_numpy(dtype=float),
        catalogue["magnitude"].to_numpy(dtype=float),
        b_value=b_value,
        df=df,
    )
    X_real = features_to_matrix(real_features)
    np.savez_compressed(
        config.FEATURES_DIR / "features_real.npz",
        X=X_real,
        log_eta1=real_features["log_eta"][:, 0],
        parent_index=real_features["parent_index"],
        full_history=real_features["full_history"],
        feature_names=np.asarray(feature_names()),
        event_ids=catalogue["event_id"].to_numpy(),
    )
    print(f"Real catalogue features      : {X_real.shape[0]} events x {X_real.shape[1]} features")

    # ---------------- synthetic catalogues ------------------------------------
    train_ids = flat["train_ids"].tolist()
    test_ids = flat["test_ids"].tolist()

    def _collect(ids: list[int]) -> dict:
        matrices, labels, catalogue_ids, log_eta1 = [], [], [], []
        times, latitudes, longitudes, magnitudes = [], [], [], []
        for catalogue_id in ids:
            single = split_flat_catalogue(flat, int(catalogue_id))
            features = compute_nnd_features(
                single["time"],
                single["latitude"],
                single["longitude"],
                single["magnitude"],
                b_value=b_value,
                df=df,
            )
            matrix = features_to_matrix(features)
            keep = features["full_history"]
            matrices.append(matrix[keep])
            labels.append(single["label"][keep])
            catalogue_ids.append(np.full(int(keep.sum()), int(catalogue_id), dtype=int))
            log_eta1.append(features["log_eta"][keep, 0])
            times.append(single["time"][keep])
            latitudes.append(single["latitude"][keep])
            longitudes.append(single["longitude"][keep])
            magnitudes.append(single["magnitude"][keep])
        return {
            "X": np.vstack(matrices).astype(np.float32),
            "y": np.concatenate(labels).astype(np.int8),
            "catalogue_id": np.concatenate(catalogue_ids),
            "log_eta1": np.concatenate(log_eta1),
            "time": np.concatenate(times),
            "latitude": np.concatenate(latitudes),
            "longitude": np.concatenate(longitudes),
            "magnitude": np.concatenate(magnitudes),
        }

    train = _collect(train_ids)
    test = _collect(test_ids)

    for split_name, data in (("train", train), ("test", test)):
        np.savez_compressed(
            config.FEATURES_DIR / f"features_{split_name}.npz",
            **data,
            feature_names=np.asarray(feature_names()),
            n_catalogues=len(train_ids) if split_name == "train" else len(test_ids),
        )

    runtime = time.time() - started
    report = {
        "nnd_parameters": nnd_parameters,
        "training_events": int(train["X"].shape[0]),
        "testing_events": int(test["X"].shape[0]),
        "test_catalogues": len(test_ids),
        "training_catalogues": len(train_ids),
        "training_triggered_fraction": float(train["y"].mean()),
        "testing_triggered_fraction": float(test["y"].mean()),
        "real_events": int(X_real.shape[0]),
        "runtime_seconds": float(runtime),
    }
    save_json(config.FEATURES_DIR / "feature_summary.json", report)

    print()
    print_table(
        ["dataset", "events", "triggered fraction"],
        [
            ("training", train["X"].shape[0], f"{train['y'].mean():.3f}"),
            ("testing", test["X"].shape[0], f"{test['y'].mean():.3f}"),
            ("real catalogue", X_real.shape[0], "not known (to be predicted)"),
        ],
    )
    print()
    print(f"Features saved to : {config.FEATURES_DIR}   ({format_seconds(runtime)})")
    return report


def load_feature_file(name: str) -> dict:
    """Load one of the saved feature archives (``train``/``test``/``real``)."""
    path = config.FEATURES_DIR / f"features_{name}.npz"
    if not path.exists():
        raise MissingPrerequisite(
            f"Feature file not found: {path}\n"
            "Run menu option 6 (Extract NND features) first."
        )
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files}


if __name__ == "__main__":  # pragma: no cover
    run_feature_extraction()
