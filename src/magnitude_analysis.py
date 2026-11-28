"""Module 2 (part 2) - magnitude of completeness and Gutenberg-Richter b-value.

Methods implemented
-------------------
* Magnitude of completeness Mc: maximum-curvature method (MAXC), verified with
  the goodness-of-fit test of Wiemer & Wyss (2000).  The final Mc is the
  lowest magnitude whose synthetic Gutenberg-Richter cumulative curve differs
  from the observed one by less than the chosen tolerance (95 % by default).
* b-value: maximum-likelihood (Aki 1965; Utsu 1965) with the Utsu (1965)
  binning correction, and the Shi & Bolt (1982) uncertainty estimate.
* a-value: from log10 N = a - b M evaluated at Mc.

The project threshold M >= 3.0 is *not* assumed to be the ETAS reference
magnitude.  The reference magnitude m0 is set to max(Mc_estimated, catalogue
minimum) because no events below the catalogue's hard cut-off exist.
"""

from __future__ import annotations

import math

import numpy as np
import pandas as pd

from . import config
from .data_preprocessing import load_processed_catalogue
from .utils import print_section, print_table, save_json

LOG10_E = math.log10(math.e)


# ---------------------------------------------------------------------------
# Basic magnitude statistics
# ---------------------------------------------------------------------------
def magnitude_bin_edges(magnitudes: np.ndarray, bin_width: float) -> np.ndarray:
    """Bin edges that contain all magnitudes and are aligned to ``bin_width``."""
    magnitudes = np.asarray(magnitudes, dtype=float)
    start = math.floor(magnitudes.min() / bin_width) * bin_width
    stop = math.floor(magnitudes.max() / bin_width) * bin_width + bin_width
    return np.round(np.arange(start, stop + bin_width / 2.0, bin_width), 10)


def incremental_counts(magnitudes: np.ndarray, bin_width: float) -> tuple[np.ndarray, np.ndarray]:
    """Non-cumulative frequency-magnitude counts and the bin centres."""
    magnitudes = np.asarray(magnitudes, dtype=float)
    edges = magnitude_bin_edges(magnitudes, bin_width)
    counts, _ = np.histogram(magnitudes, bins=edges)
    centres = (edges[:-1] + edges[1:]) / 2.0
    return centres, counts


def cumulative_counts(magnitudes: np.ndarray, bin_width: float) -> tuple[np.ndarray, np.ndarray]:
    """Cumulative number of events with M >= bin centre."""
    centres, counts = incremental_counts(magnitudes, bin_width)
    return centres, np.cumsum(counts[::-1])[::-1]


def maximum_curvature_mc(magnitudes: np.ndarray, bin_width: float) -> tuple[float, pd.DataFrame]:
    """Maximum-curvature estimate of the completeness magnitude.

    Returns the Mc estimate and the frequency table used to obtain it.
    """
    centres, counts = incremental_counts(magnitudes, bin_width)
    table = pd.DataFrame({"magnitude": centres, "count": counts})
    mc = float(centres[int(np.argmax(counts))])
    return mc, table


def estimate_b_value(
    magnitudes: np.ndarray, mc: float, bin_width: float
) -> dict:
    """Maximum-likelihood b-value with the Utsu binning correction.

    b = log10(e) / (mean(M) - (Mc - bin_width / 2))

    The uncertainty follows Shi & Bolt (1982):
    sigma_b = 2.3 * b^2 * sqrt( sum((Mi - mean)^2) / (n * (n - 1)) ).
    """
    selected = np.asarray(magnitudes, dtype=float)
    selected = selected[selected >= mc]
    n = int(selected.size)
    if n < 10:
        return {"b": float("nan"), "b_uncertainty": float("nan"), "n": n, "mean_magnitude": float("nan")}

    mean_magnitude = float(selected.mean())
    denominator = mean_magnitude - (mc - bin_width / 2.0)
    if denominator <= 0:
        return {"b": float("nan"), "b_uncertainty": float("nan"), "n": n, "mean_magnitude": mean_magnitude}

    b = LOG10_E / denominator
    residuals = selected - mean_magnitude
    sigma = 2.3 * b**2 * math.sqrt(float(np.sum(residuals**2)) / (n * (n - 1)))
    return {"b": float(b), "b_uncertainty": float(sigma), "n": n, "mean_magnitude": mean_magnitude}


def estimate_b_least_squares(magnitudes: np.ndarray, mc: float, bin_width: float) -> dict:
    """Alternative b-value from a least-squares fit of log10 N to M (for plots)."""
    centres, cumulative = cumulative_counts(magnitudes, bin_width)
    mask = (centres >= mc) & (cumulative > 0)
    if mask.sum() < 3:
        return {"b": float("nan"), "a": float("nan"), "r_squared": float("nan")}
    x = centres[mask]
    y = np.log10(cumulative[mask])
    slope, intercept = np.polyfit(x, y, 1)
    fitted = slope * x + intercept
    ss_res = float(np.sum((y - fitted) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r_squared = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return {"b": float(-slope), "a": float(intercept), "r_squared": float(r_squared)}


# ---------------------------------------------------------------------------
# Wiemer & Wyss (2000) goodness-of-fit test
# ---------------------------------------------------------------------------
def goodness_of_fit_table(
    magnitudes: np.ndarray, bin_width: float, min_events: int = 50
) -> pd.DataFrame:
    """Compute the Wiemer & Wyss goodness-of-fit R(a, b, Mc) for all candidate Mc.

    R = 100 * (1 - sum|N_observed - N_predicted| / sum N_observed), in percent.
    The predicted curve is the best-fitting Gutenberg-Richter relation for the
    events with M >= Mc.
    """
    magnitudes = np.asarray(magnitudes, dtype=float)
    centres, cumulative = cumulative_counts(magnitudes, bin_width)

    rows = []
    for index, mc in enumerate(centres):
        n_above = int(cumulative[index])
        if n_above < min_events:
            continue
        fit = estimate_b_value(magnitudes, mc, bin_width)
        if not math.isfinite(fit["b"]):
            continue
        b = fit["b"]
        # a is obtained from the cumulative number at Mc.
        a = math.log10(n_above) + b * mc
        predicted = 10.0 ** (a - b * centres[index:])
        observed = cumulative[index:].astype(float)
        denominator = float(np.sum(observed))
        if denominator <= 0:
            continue
        difference = float(np.sum(np.abs(observed - predicted)))
        r_percent = 100.0 * (1.0 - difference / denominator)
        rows.append(
            {
                "mc": float(mc),
                "n_events": n_above,
                "b_value": float(b),
                "a_value": float(a),
                "R_percent": float(r_percent),
            }
        )
    return pd.DataFrame(rows)


def select_completeness_magnitude(
    magnitudes: np.ndarray,
    bin_width: float = config.MAGNITUDE_BIN_WIDTH,
    target_percent: float = config.MCFIT_TARGET_PERCENT,
    min_events: int = config.MCFIT_MIN_EVENTS,
) -> dict:
    """Full Mc selection: maximum curvature + goodness-of-fit verification."""
    magnitudes = np.asarray(magnitudes, dtype=float)
    mc_maxc, _ = maximum_curvature_mc(magnitudes, bin_width)
    fit_table = goodness_of_fit_table(magnitudes, bin_width, min_events=min_events)

    if fit_table.empty:
        raise ValueError(
            "The catalogue is too small to estimate the magnitude of completeness "
            f"(fewer than {min_events} events above any candidate Mc)."
        )

    good = fit_table[fit_table["R_percent"] >= target_percent]
    if not good.empty:
        selected = good.iloc[0]
        rule = f"lowest Mc with goodness-of-fit R >= {target_percent:.0f}% (Wiemer & Wyss 2000)"
    else:
        relaxed = fit_table[fit_table["R_percent"] >= 90.0]
        if not relaxed.empty:
            selected = relaxed.iloc[0]
            rule = "lowest Mc with R >= 90% (95% level not reached)"
        else:
            selected = fit_table.loc[fit_table["R_percent"].idxmax()]
            rule = "Mc that maximises R (the goodness-of-fit target was not reached)"

    mc_estimate = float(selected["mc"])
    b_fit = estimate_b_value(magnitudes, mc_estimate, bin_width)
    b_ls = estimate_b_least_squares(magnitudes, mc_estimate, bin_width)

    catalogue_min = float(magnitudes.min())
    # The goodness-of-fit Mc is the *centre* of the first fully recorded
    # magnitude bin.  The lowest magnitude that is actually complete is the
    # lower edge of that bin, which is the correct ETAS reference magnitude.
    mc_lower_edge = mc_estimate - bin_width / 2.0
    reference_magnitude = max(mc_lower_edge, catalogue_min)

    return {
        "magnitude_bin_width": bin_width,
        "maximum_curvature_mc": mc_maxc,
        "selected_mc": mc_estimate,
        "selection_rule": rule,
        "goodness_of_fit_target_percent": target_percent,
        "goodness_of_fit_R_percent": float(selected["R_percent"]),
        "n_events_above_mc": int(selected["n_events"]),
        "b_value": b_fit["b"],
        "b_uncertainty": b_fit["b_uncertainty"],
        "b_method": "maximum likelihood (Aki 1965; Utsu 1965) with binning correction",
        "mean_magnitude_above_mc": b_fit["mean_magnitude"],
        "a_value": float(selected["a_value"]),
        "b_value_least_squares": b_ls["b"],
        "a_value_least_squares": b_ls["a"],
        "least_squares_r_squared": b_ls["r_squared"],
        "catalogue_min_magnitude": catalogue_min,
        "catalogue_max_magnitude": float(magnitudes.max()),
        "reference_magnitude_m0": reference_magnitude,
        "reference_magnitude_note": (
            "m0 is the lower edge of the first complete magnitude bin (Mc - bin_width/2), "
            "never below the catalogue's hard lower cut-off.  The M >= 3.0 catalogue limit "
            "is therefore not adopted automatically: it is only used when the estimated "
            "completeness magnitude reaches it."
        ),
        "goodness_of_fit_table": fit_table.to_dict(orient="records"),
    }


# ---------------------------------------------------------------------------
# Menu entry point
# ---------------------------------------------------------------------------
def run_magnitude_analysis() -> dict:
    """Menu option 3 - estimate Mc, the b-value and the GR relation."""
    print_section("Module 2 - Magnitude of completeness and b-value")

    catalogue = load_processed_catalogue()
    magnitudes = catalogue["magnitude"].to_numpy(dtype=float)

    result = select_completeness_magnitude(magnitudes)
    result["n_catalogue_events"] = int(len(catalogue))

    save_json(config.RESULTS_DIR / "magnitude_analysis.json", result)

    print(f"Catalogue events            : {len(catalogue)}")
    print(f"Maximum-curvature Mc        : {result['maximum_curvature_mc']:.2f}")
    print(f"Selected Mc                 : {result['selected_mc']:.2f}   ({result['selection_rule']})")
    print(f"Goodness-of-fit R           : {result['goodness_of_fit_R_percent']:.1f} %")
    print(f"Events with M >= Mc         : {result['n_events_above_mc']}")
    print()
    print(f"b-value (MLE)               : {result['b_value']:.3f} +/- {result['b_uncertainty']:.3f}")
    print(f"b-value (least squares)     : {result['b_value_least_squares']:.3f}")
    print(f"a-value                     : {result['a_value']:.3f}")
    print()
    print(f"ETAS reference magnitude m0 : {result['reference_magnitude_m0']:.2f}")
    print("  (not simply the M>=3.0 catalogue threshold - see the note in the results file)")
    print()
    print(f"Results saved to : {config.RESULTS_DIR / 'magnitude_analysis.json'}")

    # Show the goodness-of-fit table around the selected value.
    table = pd.DataFrame(result["goodness_of_fit_table"])
    if not table.empty:
        print()
        print("Goodness-of-fit summary (candidate Mc from the maximum down):")
        print_table(
            ["Mc", "N", "b", "R (%)"],
            [
                (row["mc"], row["n_events"], row["b_value"], row["R_percent"])
                for _, row in table.head(12).iterrows()
            ],
        )
    return result


if __name__ == "__main__":  # pragma: no cover
    run_magnitude_analysis()
