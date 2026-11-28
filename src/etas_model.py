"""Module 3 - Two-dimensional ETAS model and maximum-likelihood fitting.

Model
-----
The conditional intensity of the 8-parameter ETAS model follows
Shcherbakov & Kothari (2025), equations 4-8::

    lambda(t, x, y | H_t) = mu * u(x, y)
                          + sum_{t_i < t} kappa(m_i) g(t - t_i) f(x - x_i, y - y_i; m_i)

    kappa(m) = A * exp(alpha * (m - m0))                        (productivity)
    g(t)     = ((p - 1) / c) * (1 + t / c)^(-p)                (Omori-Utsu, normalised)
    f(r; m)  = (q - 1) / (pi * D_m^2) * (1 + r^2 / D_m^2)^(-q)  (normalised power law)
    D_m      = D * exp(0.5 * gamma * (m - m0))

with beta = b * ln(10) from the Gutenberg-Richter law.

Background density
------------------
The published code estimates a spatially varying background density u(x, y)
iteratively together with the other parameters.  This implementation estimates
u(x, y) **once** by a two-dimensional Gaussian kernel density estimate of the
epicentre distribution (bandwidth 30 km by default), normalises it so that
``integral u dA = 1`` over the study rectangle and keeps it fixed while the
eight ETAS parameters are estimated.  This is an explicitly labelled
adaptation: it reproduces the *spatial inhomogeneity* of the paper's
background without the fragile iterative non-parametric scheme, and it removes
the known degeneracy in which a very broad triggering kernel absorbs all
diffuse seismicity.  Setting ``ETAS_BACKGROUND_MODE = "uniform"`` in
``config.py`` switches to a spatially uniform background.

Physical constraints
--------------------
Two constraints are imposed through the parameter transformation:

* ``alpha < beta`` (otherwise the expected productivity diverges), and
* a branching ratio ``n = A * beta / (beta - alpha)`` smaller than 0.97
  (a subcritical sequence; the estimated catalogue size stays finite).

The likelihood is maximised with L-BFGS-B in a transformed parameter space
(logarithms for positive parameters, logistic transforms for the two bounded
ratios) from several starting points.

Boundary correction
-------------------
The spatial kernel is normalised over the infinite plane.  Because the study
region is a finite rectangle, part of the kernel lies outside it.  The
in-region fraction is computed in closed form: the marginal of the 2-D kernel
along one axis is a scaled Student-t density with ``nu = 2q - 2``, so the mass
beyond a vertical/horizontal boundary is a t-distribution tail.  Corner
double-counting is neglected (first-order correction).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Sequence

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import minimize
from scipy.stats import t as student_t

from . import config
from .data_preprocessing import load_processed_catalogue
from .utils import (
    MissingPrerequisite,
    format_seconds,
    haversine_matrix,
    load_json,
    print_section,
    print_table,
    save_json,
)

EPS = 1.0e-12


@dataclass
class ETASFitResult:
    """Container holding the fitted parameters and fit diagnostics."""

    parameter_names: list[str]
    parameters: np.ndarray
    standard_errors: np.ndarray
    log_likelihood: float
    aic: float
    branching_ratio: float
    n_events: int
    m0: float
    b_value: float
    duration_days: float
    region: dict
    boundary_correction: bool
    background_mode: str
    n_starts: int
    converged: bool
    parameters_at_bounds: list[str] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "parameter_names": self.parameter_names,
            "parameters": {
                name: float(value) for name, value in zip(self.parameter_names, self.parameters)
            },
            "parameter_units": dict(zip(self.parameter_names, config.ETAS_PARAMETER_UNITS)),
            "standard_errors": {
                name: float(value) for name, value in zip(self.parameter_names, self.standard_errors)
            },
            "log_likelihood": float(self.log_likelihood),
            "aic": float(self.aic),
            "branching_ratio": float(self.branching_ratio),
            "n_events_used": int(self.n_events),
            "reference_magnitude_m0": float(self.m0),
            "b_value": float(self.b_value),
            "duration_days": float(self.duration_days),
            "study_region": self.region,
            "time_unit": "days",
            "distance_unit": "km",
            "model": (
                "2-D ETAS, 8 parameters, Zhuang-normalised Omori-Utsu temporal kernel and "
                "power-law spatial kernel with magnitude-dependent scale length"
            ),
            "background_model": (
                "spatially varying background estimated once by a Gaussian kernel density "
                "estimate of the epicentres and held fixed (labelled adaptation of the "
                "paper's iteratively re-estimated background)"
                if self.background_mode == "kde"
                else "spatially uniform background over the study rectangle (adaptation)"
            ),
            "background_mode": self.background_mode,
            "boundary_correction": bool(self.boundary_correction),
            "constraints": (
                "alpha < beta and branching ratio < 0.97 enforced through the "
                "parameter transformation"
            ),
            "optimizer": "scipy L-BFGS-B in a transformed parameter space, multi-start",
            "n_starts": int(self.n_starts),
            "converged": bool(self.converged),
            "parameters_at_bounds": self.parameters_at_bounds,
            "notes": self.notes,
        }


class ETASModel:
    """Two-dimensional ETAS model for one earthquake catalogue.

    Parameters
    ----------
    times_days : elapsed time of each event in days (any order; sorted internally)
    latitude, longitude : epicentre coordinates in degrees
    magnitude : earthquake magnitude
    region : dictionary with lat_min/lat_max/lon_min/lon_max
    m0 : reference (completeness) magnitude
    b_value : Gutenberg-Richter b-value
    """

    def __init__(
        self,
        times_days: Sequence[float],
        latitude: Sequence[float],
        longitude: Sequence[float],
        magnitude: Sequence[float],
        region: dict,
        m0: float,
        b_value: float,
        boundary_correction: bool = config.ETAS_BOUNDARY_CORRECTION,
        background_mode: str = config.ETAS_BACKGROUND_MODE,
        background_bandwidth_km: float = config.ETAS_BACKGROUND_BANDWIDTH_KM,
    ) -> None:
        self.t = np.asarray(times_days, dtype=float)
        self.lat = np.asarray(latitude, dtype=float)
        self.lon = np.asarray(longitude, dtype=float)
        self.m = np.asarray(magnitude, dtype=float)

        if not (self.t.size == self.lat.size == self.lon.size == self.m.size):
            raise ValueError("time, latitude, longitude and magnitude must have the same length")
        if self.t.size < 50:
            raise ValueError(
                "At least 50 earthquakes are required to fit the ETAS model; "
                f"only {self.t.size} were supplied."
            )

        order = np.argsort(self.t, kind="mergesort")
        self.t, self.lat, self.lon, self.m = self.t[order], self.lat[order], self.lon[order], self.m[order]

        self.region = dict(region)
        self.m0 = float(m0)
        self.b_value = float(b_value)
        self.beta = float(b_value) * math.log(10.0)
        self.boundary_correction = bool(boundary_correction)
        self.background_mode = str(background_mode)

        # Pre-compute quantities that do not depend on the parameters.
        self.dt = self.t[None, :] - self.t[:, None]           # dt[i, j] = t_j - t_i
        self.tau = np.maximum(self.dt, 0.0)                   # only forward time
        self.r2 = haversine_matrix(self.lat, self.lon) ** 2   # squared epicentral distance [km^2]
        self.upper_mask = np.triu(np.ones((self.t.size, self.t.size), dtype=bool), k=1)
        self.duration = float(self.t[-1] - self.t[0])
        if self.duration <= 0:
            raise ValueError("The catalogue must span a positive time interval.")

        # Rectangular study region in a local km frame (for the boundary correction).
        self._reference_latitude = 0.5 * (region["lat_min"] + region["lat_max"])
        self.x_km = (self.lon - self.lon.mean()) * 111.320 * math.cos(
            math.radians(self._reference_latitude)
        )
        self.y_km = (self.lat - self.lat.mean()) * 110.574
        self.xmin = (region["lon_min"] - self.lon.mean()) * 111.320 * math.cos(
            math.radians(self._reference_latitude)
        )
        self.xmax = (region["lon_max"] - self.lon.mean()) * 111.320 * math.cos(
            math.radians(self._reference_latitude)
        )
        self.ymin = (region["lat_min"] - self.lat.mean()) * 110.574
        self.ymax = (region["lat_max"] - self.lat.mean()) * 110.574
        self.area_km2 = float((self.xmax - self.xmin) * (self.ymax - self.ymin))

        # Background density at each epicentre and its integral over the region.
        if self.background_mode == "kde":
            self.u_events, self.background_integral = self._kde_background(background_bandwidth_km)
        else:
            self.u_events = np.full(self.t.size, 1.0 / self.area_km2)
            self.background_integral = 1.0

        self.parameter_names = list(config.ETAS_PARAMETER_NAMES)
        self.alpha_max = config.ETAS_ALPHA_MAX_FRACTION * self.beta
        self.max_branching_ratio = config.ETAS_MAX_BRANCHING_RATIO
        self.theta: np.ndarray | None = None
        self.log_likelihood: float | None = None
        self.result: ETASFitResult | None = None

    # ------------------------------------------------------------------
    # Background density
    # ------------------------------------------------------------------
    def _kde_background(self, bandwidth_km: float) -> tuple[np.ndarray, float]:
        """Gaussian kernel density estimate of the epicentres on a regular grid.

        The density is normalised so that its integral over the study rectangle
        equals one; it is then interpolated at the epicentres.
        """
        n_cells = int(config.ETAS_BACKGROUND_GRID)
        x_edges = np.linspace(self.xmin, self.xmax, n_cells + 1)
        y_edges = np.linspace(self.ymin, self.ymax, n_cells + 1)
        histogram, _, _ = np.histogram2d(self.y_km, self.x_km, bins=[y_edges, x_edges])

        cell_x = float(x_edges[1] - x_edges[0])
        cell_y = float(y_edges[1] - y_edges[0])
        cell_area = cell_x * cell_y

        sigma = max(bandwidth_km / cell_x, 0.5)
        density = gaussian_filter(histogram, sigma=sigma, mode="constant")
        density /= max(density.sum() * cell_area, EPS)

        # Bilinear interpolation of the cell-centred density at every epicentre.
        x_centres = 0.5 * (x_edges[:-1] + x_edges[1:])
        y_centres = 0.5 * (y_edges[:-1] + y_edges[1:])
        fx = np.clip((self.x_km - x_centres[0]) / cell_x, 0.0, n_cells - 1.000001)
        fy = np.clip((self.y_km - y_centres[0]) / cell_y, 0.0, n_cells - 1.000001)
        ix = np.floor(fx).astype(int)
        iy = np.floor(fy).astype(int)
        tx = fx - ix
        ty = fy - iy

        u = (
            density[iy, ix] * (1 - tx) * (1 - ty)
            + density[iy, ix + 1] * tx * (1 - ty)
            + density[iy + 1, ix] * (1 - tx) * ty
            + density[iy + 1, ix + 1] * tx * ty
        )
        u = np.maximum(u, 0.02 * float(np.median(u)))
        return u, float(density.sum() * cell_area)

    # ------------------------------------------------------------------
    # Model components
    # ------------------------------------------------------------------
    def _spatial_fraction_inside_region(self, D: float, gamma: float, q: float) -> np.ndarray:
        """Fraction of each event's spatial kernel that falls inside the region."""
        if not self.boundary_correction:
            return np.ones(self.t.size)

        dm = self.m - self.m0
        scale = D * np.exp(0.5 * gamma * dm)          # magnitude dependent scale length D_m
        nu = max(2.0 * q - 2.0, 1.0e-3)
        s = np.maximum(scale / math.sqrt(nu), 1.0e-9)

        # The marginal along one axis is a scaled Student-t distribution, nu = 2q - 2.
        left = student_t.sf(np.maximum(self.x_km - self.xmin, 0.0) / s, nu)
        right = student_t.sf(np.maximum(self.xmax - self.x_km, 0.0) / s, nu)
        bottom = student_t.sf(np.maximum(self.y_km - self.ymin, 0.0) / s, nu)
        top = student_t.sf(np.maximum(self.ymax - self.y_km, 0.0) / s, nu)

        fraction = 1.0 - (left + right + bottom + top)
        return np.clip(fraction, 0.02, 1.0)

    def triggering_rate(self, theta: np.ndarray) -> np.ndarray:
        """Sum of the triggering kernels evaluated at every event time."""
        _, A, alpha, c, p, D, q, gamma = theta
        dm = self.m - self.m0

        kappa = A * np.exp(alpha * dm)
        scale_sq = (D**2) * np.exp(gamma * dm)

        temporal = ((p - 1.0) / c) * (1.0 + self.tau / c) ** (-p)
        np.fill_diagonal(temporal, 0.0)

        spatial = ((q - 1.0) / (math.pi * scale_sq[:, None])) * (
            1.0 + self.r2 / scale_sq[:, None]
        ) ** (-q)

        contributions = kappa[:, None] * temporal * spatial
        contributions = np.where(self.upper_mask, contributions, 0.0)
        return contributions.sum(axis=0)

    def negative_log_likelihood(self, theta: np.ndarray) -> float:
        """Negative log-likelihood of the catalogue (the quantity minimised)."""
        theta = np.asarray(theta, dtype=float)
        mu, A, alpha, c, p, D, q, gamma = theta
        dm = self.m - self.m0

        # --- data term: log of the conditional intensity at every event ---------
        triggering = self.triggering_rate(theta)
        background = mu * self.u_events
        intensity = background + triggering
        log_intensity = np.where(intensity > 1.0e-25, np.log(np.maximum(intensity, EPS)), -50.0)

        # --- compensator: integral of the intensity over time and space ---------
        kappa = A * np.exp(alpha * dm)
        time_remaining = np.maximum(self.duration - (self.t - self.t[0]), 0.0)
        omori_integral = 1.0 - (1.0 + time_remaining / c) ** (1.0 - p)
        spatial_fraction = self._spatial_fraction_inside_region(D, gamma, q)
        expected_aftershocks = float(np.sum(kappa * omori_integral * spatial_fraction))
        # mu is the total background rate over the region [events/day], so the
        # expected number of background events is mu * duration.
        expected_background = mu * self.background_integral * self.duration

        value = -(float(np.sum(log_intensity)) - expected_background - expected_aftershocks)
        if not math.isfinite(value):
            return 1.0e12
        return value

    def log_likelihood_value(self, theta: np.ndarray) -> float:
        """Positive log-likelihood (convenience wrapper)."""
        return -self.negative_log_likelihood(theta)

    # ------------------------------------------------------------------
    # Parameter transformation (physical constraints)
    # ------------------------------------------------------------------
    @staticmethod
    def _sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-max(min(x, 50.0), -50.0)))

    @staticmethod
    def _logit(p: float) -> float:
        p = min(max(p, 1.0e-6), 1.0 - 1.0e-6)
        return math.log(p / (1.0 - p))

    def unpack(self, x: np.ndarray) -> np.ndarray:
        """Map the unconstrained optimisation vector to the 8 model parameters."""
        mu = math.exp(float(np.clip(x[0], -30.0, 30.0)))
        alpha = self.alpha_max * self._sigmoid(x[2])
        branching = self.max_branching_ratio * self._sigmoid(x[1])
        A = branching * (self.beta - alpha) / self.beta
        c = math.exp(float(np.clip(x[3], -30.0, 30.0)))
        p = 1.0 + math.exp(float(np.clip(x[4], -30.0, 30.0)))
        D = math.exp(float(np.clip(x[5], -30.0, 30.0)))
        q = 1.0 + math.exp(float(np.clip(x[6], -30.0, 30.0)))
        gamma = math.exp(float(np.clip(x[7], -30.0, 30.0)))
        return np.array([mu, A, alpha, c, p, D, q, gamma], dtype=float)

    def pack(self, theta: np.ndarray) -> np.ndarray:
        """Inverse of :meth:`unpack` (used to start the optimiser)."""
        mu, A, alpha, c, p, D, q, gamma = np.asarray(theta, dtype=float)
        alpha = min(alpha, 0.999 * self.alpha_max)
        branching = A * self.beta / (self.beta - alpha) if alpha < self.beta else 0.5
        branching = min(max(branching / self.max_branching_ratio, 1.0e-5), 1.0 - 1.0e-5)
        return np.array(
            [
                math.log(max(mu, 1.0e-8)),
                self._logit(branching),
                self._logit(min(alpha / self.alpha_max, 1.0 - 1.0e-6)),
                math.log(max(c, 1.0e-5)),
                math.log(max(p - 1.0, 1.0e-4)),
                math.log(max(D, 1.0e-3)),
                math.log(max(q - 1.0, 1.0e-3)),
                math.log(max(gamma, 1.0e-4)),
            ]
        )

    def _optimisation_bounds(self) -> list[tuple[float, float]]:
        return [
            (math.log(1.0e-5), math.log(100.0)),          # mu
            (-8.0, 8.0),                                   # branching ratio (sigmoid)
            (-8.0, 8.0),                                   # alpha / alpha_max (sigmoid)
            (math.log(1.0e-4), math.log(20.0)),            # c
            (math.log(0.01), math.log(3.0)),               # p - 1
            (math.log(0.05), math.log(300.0)),             # D
            (math.log(0.2), math.log(4.0)),                # q - 1  (q >= 1.2)
            (math.log(0.01), math.log(5.0)),               # gamma
        ]

    def _objective(self, x: np.ndarray) -> float:
        return self.negative_log_likelihood(self.unpack(x))

    # ------------------------------------------------------------------
    # Fitting
    # ------------------------------------------------------------------
    def _initial_vectors(self, n_starts: int) -> list[np.ndarray]:
        """Physically sensible starting parameters for the multi-start search."""
        mean_rate = float(self.t.size) / self.duration
        mu_guess = max(0.4 * mean_rate, 1.0e-4)
        candidates = [
            [mu_guess, 0.10, 1.2, 0.020, 1.10, 2.0, 1.6, 1.0],
            [0.6 * mu_guess, 0.25, 1.6, 0.001, 1.15, 1.0, 1.8, 0.5],
            [1.2 * mu_guess, 0.05, 0.9, 0.100, 1.05, 5.0, 1.4, 1.5],
        ]
        return [self.pack(np.asarray(candidate, dtype=float)) for candidate in candidates[:n_starts]]

    def fit(self, n_starts: int = config.ETAS_N_STARTS, verbose: bool = True) -> ETASFitResult:
        """Estimate the parameters by bounded maximum likelihood (multi-start)."""
        if self.t.size < 100:
            raise ValueError(
                "The ETAS fit needs at least 100 events above the reference magnitude. "
                f"Only {self.t.size} are available."
            )

        started = time.time()
        best_value = np.inf
        best_theta = None
        n_success = 0

        for index, start in enumerate(self._initial_vectors(n_starts), start=1):
            try:
                result = minimize(
                    self._objective,
                    start,
                    method="L-BFGS-B",
                    bounds=self._optimisation_bounds(),
                    options={
                        "maxiter": config.ETAS_MAX_ITERATIONS,
                        "maxfun": 20 * config.ETAS_MAX_ITERATIONS,
                        "ftol": 1e-10,
                        "gtol": 1e-7,
                    },
                )
            except Exception as exc:  # noqa: BLE001 - reported to the user
                if verbose:
                    print(f"  start {index}: optimisation failed ({exc})")
                continue

            theta = self.unpack(result.x)
            value = self.negative_log_likelihood(theta)
            if not np.all(np.isfinite(theta)) or not math.isfinite(value):
                continue
            n_success += 1
            if verbose:
                print(
                    f"  start {index}: negative log-likelihood = {value:.2f} "
                    f"({result.nit} iterations)"
                )
            if value < best_value:
                best_value = float(value)
                best_theta = theta

        if best_theta is None:
            raise RuntimeError(
                "The ETAS maximum-likelihood estimation failed for every starting point.\n"
                "This usually means the catalogue is too small or too clustered.  "
                "Check the cleaned catalogue and the estimated Mc."
            )

        self.theta = best_theta
        self.log_likelihood = -best_value
        standard_errors = self._parameter_standard_errors(best_theta)
        branching_ratio = self.branching_ratio(best_theta)

        at_bounds = []
        if branching_ratio > 0.95 * self.max_branching_ratio:
            at_bounds.append("branching ratio at its upper bound")
        if best_theta[2] > 0.95 * self.alpha_max:
            at_bounds.append("alpha near its upper bound beta")
        if best_theta[6] < 1.25:
            at_bounds.append("q near its lower bound (spatial kernel very broad)")
        if best_theta[5] < 0.1 or best_theta[5] > 200.0:
            at_bounds.append("D at a search bound")

        notes = []
        if at_bounds:
            notes.append(
                "The fit is close to a parameter bound (" + "; ".join(at_bounds) + "). "
                "The corresponding parameters are constrained by the bound rather than "
                "freely determined by the data, which is expected for a catalogue of this size."
            )
        if n_success < n_starts:
            notes.append(f"Only {n_success} of {n_starts} starting points converged.")

        self.result = ETASFitResult(
            parameter_names=self.parameter_names,
            parameters=best_theta,
            standard_errors=standard_errors,
            log_likelihood=float(self.log_likelihood),
            aic=float(2 * len(best_theta) - 2 * self.log_likelihood),
            branching_ratio=branching_ratio,
            n_events=int(self.t.size),
            m0=self.m0,
            b_value=self.b_value,
            duration_days=self.duration,
            region=self.region,
            boundary_correction=self.boundary_correction,
            background_mode=self.background_mode,
            n_starts=int(n_starts),
            converged=bool(n_success > 0),
            parameters_at_bounds=at_bounds,
            notes=notes,
        )

        if verbose:
            print(f"\n  ETAS fit finished in {format_seconds(time.time() - started)}")
        return self.result

    def _parameter_standard_errors(self, theta: np.ndarray) -> np.ndarray:
        """Standard errors from the inverse of the observed Fisher information."""
        n = theta.size
        steps = 1.0e-4 * np.maximum(np.abs(theta), 0.05)

        def f(vector: np.ndarray) -> float:
            return self.negative_log_likelihood(vector)

        f0 = f(theta)
        hessian = np.zeros((n, n))
        try:
            for i in range(n):
                step_i = steps[i]
                plus = theta.copy()
                minus = theta.copy()
                plus[i] += step_i
                minus[i] -= step_i
                hessian[i, i] = (f(plus) - 2.0 * f0 + f(minus)) / step_i**2
                for j in range(i):
                    step_j = steps[j]
                    pp, pm, mp, mm = theta.copy(), theta.copy(), theta.copy(), theta.copy()
                    pp[i] += step_i
                    pp[j] += step_j
                    pm[i] += step_i
                    pm[j] -= step_j
                    mp[i] -= step_i
                    mp[j] += step_j
                    mm[i] -= step_i
                    mm[j] -= step_j
                    hessian[i, j] = hessian[j, i] = (
                        f(pp) - f(pm) - f(mp) + f(mm)
                    ) / (4.0 * step_i * step_j)

            covariance = np.linalg.inv(hessian)
            diagonal = np.diag(covariance)
            errors = np.sqrt(np.abs(diagonal))
            errors[diagonal <= 0] = np.nan
            return errors
        except (np.linalg.LinAlgError, ValueError, FloatingPointError):
            return np.full(n, np.nan)

    def branching_ratio(self, theta: np.ndarray) -> float:
        """Mean number of first-generation children per earthquake.

        For a Gutenberg-Richter magnitude distribution with rate beta,
        n = A * beta / (beta - alpha), provided alpha < beta.
        """
        _, A, alpha, _, _, _, _, _ = theta
        if alpha >= self.beta:
            return float("inf")
        return float(A * self.beta / (self.beta - alpha))

    # ------------------------------------------------------------------
    # Derived quantities
    # ------------------------------------------------------------------
    def background_probabilities(self, theta: np.ndarray | None = None) -> np.ndarray:
        """Probability that each event is a background event (Zhuang et al. 2002).

        phi_j = mu u(x_j, y_j) / lambda(t_j, x_j, y_j | H_tj)
        """
        theta = self.theta if theta is None else np.asarray(theta, dtype=float)
        if theta is None:
            raise RuntimeError("Call fit() before asking for background probabilities.")
        mu = theta[0]
        intensity = mu * self.u_events + self.triggering_rate(theta)
        return np.clip(mu * self.u_events / np.maximum(intensity, EPS), 0.0, 1.0)

    def expected_number_of_events(self) -> float:
        """Expected catalogue size implied by the fitted model."""
        if self.result is None:
            raise RuntimeError("Call fit() first.")
        ratio = self.result.branching_ratio
        if not math.isfinite(ratio) or ratio >= 1.0:
            return float("inf")
        return float(
            self.result.parameters[0] * self.background_integral * self.duration / (1.0 - ratio)
        )


# ---------------------------------------------------------------------------
# Background probabilities for arbitrary catalogues
# ---------------------------------------------------------------------------
def background_probabilities_for_arrays(
    times_days: np.ndarray,
    latitude: np.ndarray,
    longitude: np.ndarray,
    magnitude: np.ndarray,
    m0: float,
    b_value: float,
    parameters: dict,
    region: dict | None = None,
) -> np.ndarray:
    """ETAS background probability of every event of one catalogue.

    All events are expected to satisfy ``magnitude >= m0`` (the validity range
    of the fitted model).
    """
    model = ETASModel(
        times_days=times_days,
        latitude=latitude,
        longitude=longitude,
        magnitude=magnitude,
        region=region or config.STUDY_REGION,
        m0=m0,
        b_value=b_value,
    )
    theta = np.asarray([float(parameters[name]) for name in config.ETAS_PARAMETER_NAMES])
    return model.background_probabilities(theta)


def background_probabilities_for_catalogue(
    catalogue,
    magnitude_result: dict,
    etas_payload: dict,
) -> np.ndarray:
    """Background probabilities for the cleaned catalogue (NaN below m0).

    Events below the reference magnitude are outside the range where the ETAS
    model was fitted, so they receive ``NaN`` instead of a made-up value.
    """
    m0 = float(magnitude_result["reference_magnitude_m0"])
    b_value = float(magnitude_result["b_value"])

    magnitude_array = catalogue["magnitude"].to_numpy(dtype=float)
    mask = magnitude_array >= m0 - 1e-9
    probabilities = np.full(len(catalogue), np.nan, dtype=float)
    if not mask.any():
        return probabilities

    subset = catalogue.loc[mask]
    probabilities[mask] = background_probabilities_for_arrays(
        times_days=subset["days_since_start"].to_numpy(dtype=float),
        latitude=subset["latitude"].to_numpy(dtype=float),
        longitude=subset["longitude"].to_numpy(dtype=float),
        magnitude=subset["magnitude"].to_numpy(dtype=float),
        m0=m0,
        b_value=b_value,
        parameters=etas_payload["parameters"],
    )
    return probabilities


# ---------------------------------------------------------------------------
# Menu entry point
# ---------------------------------------------------------------------------
def fit_etas_from_catalogue(
    catalogue, magnitude_result: dict, verbose: bool = True
) -> tuple[ETASModel, ETASFitResult]:
    """Build and fit the ETAS model for a cleaned catalogue."""
    m0 = float(magnitude_result["reference_magnitude_m0"])
    b_value = float(magnitude_result["b_value"])
    if not math.isfinite(b_value) or b_value <= 0:
        raise ValueError("A positive Gutenberg-Richter b-value is required to fit ETAS.")

    subset = catalogue[catalogue["magnitude"] >= m0 - 1e-9]
    if len(subset) < 100:
        raise ValueError(
            f"Only {len(subset)} events have M >= m0 = {m0:.2f}.  The ETAS fit needs at least 100."
        )

    model = ETASModel(
        times_days=subset["days_since_start"].to_numpy(dtype=float),
        latitude=subset["latitude"].to_numpy(dtype=float),
        longitude=subset["longitude"].to_numpy(dtype=float),
        magnitude=subset["magnitude"].to_numpy(dtype=float),
        region=magnitude_result.get("study_region", config.STUDY_REGION),
        m0=m0,
        b_value=b_value,
    )
    result = model.fit(verbose=verbose)
    return model, result


def run_etas_fit() -> dict:
    """Menu option 4 - fit the ETAS model and save the parameters."""
    print_section("Module 3 - ETAS model fitting")

    magnitude_path = config.RESULTS_DIR / "magnitude_analysis.json"
    if not magnitude_path.exists():
        raise MissingPrerequisite(
            "The magnitude analysis results do not exist yet.\n"
            "Run menu option 3 (Magnitude completeness and b-value) first."
        )
    magnitude_result = load_json(magnitude_path)
    catalogue = load_processed_catalogue()

    m0 = float(magnitude_result["reference_magnitude_m0"])
    n_used = int((catalogue["magnitude"] >= m0 - 1e-9).sum())
    print(f"Reference magnitude m0      : {m0:.2f}")
    print(f"b-value                     : {magnitude_result['b_value']:.3f}")
    print(f"Events used in the ETAS fit : {n_used} of {len(catalogue)}")
    print("Background model            : " + (
        "Gaussian kernel density estimate of the epicentres (fixed)"
        if config.ETAS_BACKGROUND_MODE == "kde"
        else "spatially uniform"
    ))
    print("\nEstimating 8 parameters by bounded maximum likelihood (this can take a minute)...")

    model, result = fit_etas_from_catalogue(catalogue, magnitude_result)

    payload = result.as_dict()
    payload["study_region"] = config.STUDY_REGION
    payload["expected_total_events"] = model.expected_number_of_events()
    payload["magnitude_analysis_source"] = "results/magnitude_analysis.json"
    save_json(config.RESULTS_DIR / "etas_parameters.json", payload)

    print()
    print_table(
        ["parameter", "estimate", "std. error", "unit"],
        [
            (name, value, error, unit)
            for name, value, error, unit in zip(
                payload["parameter_names"],
                result.parameters,
                result.standard_errors,
                config.ETAS_PARAMETER_UNITS,
            )
        ],
    )
    print()
    print(f"Log-likelihood              : {result.log_likelihood:.3f}")
    print(f"AIC                         : {result.aic:.3f}")
    print(f"Branching ratio             : {result.branching_ratio:.3f}")
    print(f"Expected catalogue size     : {model.expected_number_of_events():.1f} events")
    for note in result.notes:
        print(f"NOTE: {note}")
    print()
    print(f"ETAS parameters saved to : {config.RESULTS_DIR / 'etas_parameters.json'}")
    return payload


if __name__ == "__main__":  # pragma: no cover
    run_etas_fit()
