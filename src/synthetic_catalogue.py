"""Module 4 - Synthetic catalogue generation with known labels.

The simulation is the branching (cascade) procedure used by the MATLAB
implementation (``etas2d_simulator.m`` / ``etas2d_sequence.m``) and described
in Shcherbakov & Kothari (2025):

1. Background events are drawn from a Poisson process with rate ``mu`` over the
   catalogue duration; times and epicentres are uniform inside the study
   region, magnitudes follow the Gutenberg-Richter law.
2. Every event with magnitude >= m0 produces
   ``n_children ~ Poisson(A * exp(alpha * (m - m0)))`` first-generation
   aftershocks.
3. Aftershock times follow the inverted Omori-Utsu kernel
   ``tau = c * ((1 - u)^(1 / (1 - p)) - 1)``; aftershock offsets follow the
   inverted normalised power-law spatial kernel
   ``r = D_m * sqrt((1 - u)^(1 / (1 - q)) - 1)`` with a uniformly random
   azimuth and ``D_m = D * exp(0.5 * gamma * (m - m0))``.
4. Branches continue recursively for children with magnitude >= m0.

Each event stores its generation ``rank``: 1 = background event, >= 2 =
triggered event.  ``Type2 = (rank > 1)`` is therefore the *known* label used
for supervised training.  No label of the real catalogue is ever invented.

Following the paper, 200 catalogues are simulated and split into 100 training
and 100 testing catalogues (configurable in ``config.py``).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .data_preprocessing import load_processed_catalogue
from .utils import (
    MissingPrerequisite,
    format_seconds,
    load_json,
    print_section,
    print_table,
    save_json,
)

KM_PER_DEG_LAT = 110.574
KM_PER_DEG_LON_EQUATOR = 111.320


def _parameter_vector(params: dict) -> np.ndarray:
    return np.asarray([float(params[name]) for name in config.ETAS_PARAMETER_NAMES], dtype=float)


def simulate_etas_catalogue(
    parameters: np.ndarray,
    m0: float,
    b_value: float,
    region: dict,
    duration_days: float,
    rng: np.random.Generator,
    max_events: int = config.SYNTHETIC_MAX_EVENTS,
) -> dict:
    """Simulate one labelled ETAS catalogue.

    Returns a dictionary with numpy arrays ``time``, ``latitude``,
    ``longitude``, ``magnitude``, ``rank`` and the derived integer labels
    ``label`` (0 = background, 1 = triggered).
    """
    mu, A, alpha, c, p, D, q, gamma = np.asarray(parameters, dtype=float)
    beta = b_value * math.log(10.0)

    lat_min, lat_max = region["lat_min"], region["lat_max"]
    lon_min, lon_max = region["lon_min"], region["lon_max"]

    # ---------------- 1. background earthquakes -------------------------------
    n_background = int(rng.poisson(max(mu, 0.0) * duration_days))
    n_background = min(n_background, max_events)

    times = list(rng.uniform(0.0, duration_days, n_background))
    latitudes = list(rng.uniform(lat_min, lat_max, n_background))
    longitudes = list(rng.uniform(lon_min, lon_max, n_background))
    magnitudes = list(m0 + rng.exponential(1.0 / beta, n_background))
    ranks = [1] * n_background

    # ---------------- 2. recursive branching ----------------------------------
    # Each stack entry is the index of a parent event that may still trigger.
    stack = list(range(n_background))
    truncated = False

    while stack:
        if len(times) >= max_events:
            truncated = True
            break
        parent = stack.pop()
        parent_magnitude = magnitudes[parent]
        if parent_magnitude < m0:
            continue

        expected_children = A * math.exp(alpha * (parent_magnitude - m0))
        if not math.isfinite(expected_children) or expected_children <= 0:
            continue
        n_children = int(rng.poisson(expected_children))
        if n_children <= 0:
            continue

        # --- times: invert the normalised Omori-Utsu survivor function --------
        u_time = np.clip(rng.uniform(0.0, 1.0, n_children), 1e-12, 1.0 - 1e-12)
        child_times = times[parent] + c * (u_time ** (1.0 / (1.0 - p)) - 1.0)

        # --- space: invert the normalised power-law kernel --------------------
        scale = D * math.exp(0.5 * gamma * (parent_magnitude - m0))
        u_space = np.clip(rng.uniform(0.0, 1.0, n_children), 1e-12, 1.0 - 1e-12)
        radius = scale * np.sqrt(np.maximum(u_space ** (1.0 / (1.0 - q)) - 1.0, 0.0))
        azimuth = rng.uniform(0.0, 2.0 * math.pi, n_children)
        dx = radius * np.cos(azimuth)
        dy = radius * np.sin(azimuth)

        child_lat = latitudes[parent] + dy / KM_PER_DEG_LAT
        child_lon = longitudes[parent] + dx / (
            KM_PER_DEG_LON_EQUATOR * math.cos(math.radians(latitudes[parent]))
        )

        # --- magnitudes -------------------------------------------------------
        child_magnitudes = m0 + rng.exponential(1.0 / beta, n_children)

        inside = (
            (child_times >= 0.0)
            & (child_times <= duration_days)
            & (child_lat >= lat_min)
            & (child_lat <= lat_max)
            & (child_lon >= lon_min)
            & (child_lon <= lon_max)
        )

        for index in np.nonzero(inside)[0]:
            if len(times) >= max_events:
                truncated = True
                break
            times.append(float(child_times[index]))
            latitudes.append(float(child_lat[index]))
            longitudes.append(float(child_lon[index]))
            magnitudes.append(float(child_magnitudes[index]))
            ranks.append(int(ranks[parent]) + 1)
            if child_magnitudes[index] >= m0:
                stack.append(len(times) - 1)

    time_array = np.asarray(times, dtype=float)
    order = np.argsort(time_array, kind="mergesort")

    # Magnitudes are stored with two decimals, like a real catalogue.
    magnitude_array = np.round(np.asarray(magnitudes, dtype=float)[order], 2)
    rank_array = np.asarray(ranks, dtype=int)[order]

    return {
        "time": time_array[order],
        "latitude": np.asarray(latitudes, dtype=float)[order],
        "longitude": np.asarray(longitudes, dtype=float)[order],
        "magnitude": magnitude_array,
        "rank": rank_array,
        "label": (rank_array > 1).astype(int),
        "truncated": truncated,
    }


def generate_synthetic_catalogues(
    etas_parameters: dict,
    m0: float,
    b_value: float,
    duration_days: float,
    n_catalogues: int,
    seed: int = config.RANDOM_SEED,
    verbose: bool = True,
) -> list[dict]:
    """Simulate ``n_catalogues`` labelled catalogues using the fitted model.

    ``etas_parameters`` is the dictionary of the eight fitted parameters and
    ``m0`` the reference magnitude used when the model was fitted.
    """
    parameters = _parameter_vector(etas_parameters)
    region = config.STUDY_REGION

    rng = np.random.default_rng(seed)
    catalogues: list[dict] = []
    minimum_events = 200

    for index in range(n_catalogues):
        catalogue = simulate_etas_catalogue(
            parameters=parameters,
            m0=m0,
            b_value=b_value,
            region=region,
            duration_days=duration_days,
            rng=rng,
        )
        attempts = 0
        while len(catalogue["time"]) < minimum_events and attempts < 3:
            attempts += 1
            catalogue = simulate_etas_catalogue(
                parameters=parameters,
                m0=m0,
                b_value=b_value,
                region=region,
                duration_days=duration_days,
                rng=rng,
            )
        catalogue["catalogue_id"] = index + 1
        catalogue["duration_days"] = float(duration_days)
        catalogues.append(catalogue)

        if verbose and ((index + 1) % 25 == 0 or index == 0 or index + 1 == n_catalogues):
            print(f"  simulated catalogue {index + 1}/{n_catalogues}", end="\r")

    if verbose:
        print()
    return catalogues


def _flatten_catalogues(catalogues: list[dict]) -> dict:
    """Concatenate a list of catalogues into flat arrays for a single .npz."""
    keys = ["time", "latitude", "longitude", "magnitude", "rank", "label", "catalogue_id"]
    flat = {key: [] for key in keys}
    catalogue_index = []
    for catalogue in catalogues:
        n = len(catalogue["time"])
        catalogue_index.append(n)
        for key in keys:
            if key == "catalogue_id":
                flat[key].append(np.full(n, catalogue["catalogue_id"], dtype=int))
            else:
                flat[key].append(np.asarray(catalogue[key]))
    return {
        "catalogue_index": np.asarray(catalogue_index, dtype=int),
        **{key: np.concatenate(values) if values else np.array([]) for key, values in flat.items()},
    }


def run_synthetic_generation() -> dict:
    """Menu option 5 - simulate the training and testing catalogues."""
    print_section("Module 4 - Synthetic earthquake catalogue generation")

    etas_path = config.RESULTS_DIR / "etas_parameters.json"
    if not etas_path.exists():
        raise MissingPrerequisite(
            "The ETAS parameters do not exist yet.\n"
            "Run menu option 4 (Fit ETAS model) first."
        )
    etas = load_json(etas_path)
    catalogue = load_processed_catalogue()

    duration_days = float(etas["duration_days"])
    b_value = float(etas["b_value"])
    m0 = float(etas["reference_magnitude_m0"])

    n_total = int(config.N_SYNTHETIC_CATALOGUES)
    n_train = int(config.N_TRAINING_CATALOGUES)
    n_test = int(config.N_TEST_CATALOGUES)
    if n_train + n_test > n_total:
        raise ValueError(
            "N_TRAINING_CATALOGUES + N_TEST_CATALOGUES must not exceed N_SYNTHETIC_CATALOGUES."
        )

    print(f"ETAS model          : {etas['model']}")
    print(f"Reference magnitude : m0 = {m0:.2f}, b = {b_value:.3f}")
    print(f"Duration            : {duration_days:.1f} days (same as the real catalogue)")
    print(f"Catalogues          : {n_total} (training {n_train}, testing {n_test})")
    print("Simulating...")

    started = time.time()
    catalogues = generate_synthetic_catalogues(
        etas["parameters"], m0, b_value, duration_days, n_total, verbose=True
    )
    runtime = time.time() - started

    sizes = np.array([len(c["time"]) for c in catalogues])
    fractions = np.array([c["label"].mean() if len(c["label"]) else np.nan for c in catalogues])
    truncated = int(sum(bool(c["truncated"]) for c in catalogues))
    too_small = int((sizes < 200).sum())

    # Deterministic 100/100 split.
    rng = np.random.default_rng(config.RANDOM_SEED + 7)
    order = rng.permutation(n_total)
    train_ids = np.sort(order[:n_train]) + 1
    test_ids = np.sort(order[n_train : n_train + n_test]) + 1

    training_set = set(train_ids.tolist())
    for simulated in catalogues:
        simulated["split"] = "train" if simulated["catalogue_id"] in training_set else "test"

    config.SYNTHETIC_DIR.mkdir(parents=True, exist_ok=True)
    flat = _flatten_catalogues(catalogues)
    np.savez_compressed(
        config.SYNTHETIC_DIR / "synthetic_catalogues.npz",
        **flat,
        train_ids=train_ids,
        test_ids=test_ids,
        m0=m0,
        b_value=b_value,
        duration_days=duration_days,
    )

    summary_rows = []
    for simulated in catalogues:
        n = len(simulated["time"])
        summary_rows.append(
            {
                "catalogue_id": simulated["catalogue_id"],
                "split": simulated["split"],
                "n_events": n,
                "n_background": int((simulated["label"] == 0).sum()),
                "n_triggered": int((simulated["label"] == 1).sum()),
                "triggered_fraction": float(simulated["label"].mean()) if n else np.nan,
                "truncated_at_cap": bool(simulated["truncated"]),
            }
        )
    summary = pd.DataFrame(summary_rows)
    summary.to_csv(config.SYNTHETIC_DIR / "synthetic_catalogue_summary.csv", index=False)

    # Save a few individual catalogues so the user can inspect them.
    for simulated in catalogues[: int(config.N_SYNTHETIC_SAMPLES_SAVED)]:
        n = len(simulated["time"])
        pd.DataFrame(
            {
                "event_id": np.arange(1, n + 1),
                "time_days": simulated["time"],
                "latitude": simulated["latitude"],
                "longitude": simulated["longitude"],
                "magnitude": simulated["magnitude"],
                "rank": simulated["rank"],
                "label": simulated["label"],
                "label_name": np.where(simulated["label"] == 1, "triggered", "background"),
            }
        ).to_csv(
            config.SYNTHETIC_DIR / f"synthetic_catalogue_{simulated['catalogue_id']:03d}.csv",
            index=False,
        )

    report = {
        "n_catalogues": n_total,
        "n_training": n_train,
        "n_testing": n_test,
        "training_catalogue_ids": train_ids.tolist(),
        "testing_catalogue_ids": test_ids.tolist(),
        "mean_events_per_catalogue": float(sizes.mean()),
        "std_events_per_catalogue": float(sizes.std(ddof=1)) if sizes.size > 1 else 0.0,
        "min_events": int(sizes.min()),
        "max_events": int(sizes.max()),
        "mean_triggered_fraction": float(np.nanmean(fractions)),
        "real_catalogue_events": int(len(catalogue)),
        "catalogues_hitting_event_cap": truncated,
        "catalogues_below_200_events": too_small,
        "simulation_runtime_seconds": float(runtime),
        "reference_magnitude_m0": m0,
        "b_value": b_value,
        "duration_days": duration_days,
        "simulation_method": (
            "branching cascade (background Poisson + Poisson productivity + inverted Omori-Utsu "
            "and power-law kernels), labels from the generation rank"
        ),
        "label_definition": "label = 0 for background (rank 1), label = 1 for triggered (rank >= 2)",
    }
    save_json(config.SYNTHETIC_DIR / "synthetic_summary.json", report)

    print()
    print_table(
        ["quantity", "value"],
        [
            ("catalogues simulated", n_total),
            ("mean events / catalogue", f"{sizes.mean():.1f}"),
            ("events per catalogue range", f"{sizes.min()} - {sizes.max()}"),
            ("mean triggered fraction", f"{np.nanmean(fractions):.3f}"),
            ("real catalogue events", len(catalogue)),
            ("catalogues at the event cap", truncated),
            ("runtime", format_seconds(runtime)),
        ],
    )
    if truncated:
        print(
            "WARNING: at least one simulated catalogue reached the event cap "
            f"({config.SYNTHETIC_MAX_EVENTS}).  The fitted branching ratio is probably close to 1."
        )
    print()
    print(f"Synthetic catalogues saved to : {config.SYNTHETIC_DIR}")
    return report


def load_synthetic_catalogues() -> dict:
    """Load the flattened synthetic catalogues saved by menu option 5."""
    path = config.SYNTHETIC_DIR / "synthetic_catalogues.npz"
    if not path.exists():
        raise MissingPrerequisite(
            "No synthetic catalogues were found.\n"
            "Run menu option 5 (Generate synthetic earthquake catalogues) first."
        )
    data = np.load(path, allow_pickle=False)
    return {key: data[key] for key in data.files}


def split_flat_catalogue(flat: dict, catalogue_id: int) -> dict:
    """Extract a single catalogue from the flattened arrays."""
    index = flat["catalogue_index"]
    start = int(index[: catalogue_id - 1].sum())
    stop = start + int(index[catalogue_id - 1])
    return {
        "time": flat["time"][start:stop],
        "latitude": flat["latitude"][start:stop],
        "longitude": flat["longitude"][start:stop],
        "magnitude": flat["magnitude"][start:stop],
        "rank": flat["rank"][start:stop],
        "label": flat["label"][start:stop],
    }


if __name__ == "__main__":  # pragma: no cover
    run_synthetic_generation()
