"""Small shared helper functions used by several modules."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

# Mean Earth radius (IUGG) in kilometres.
EARTH_RADIUS_KM = 6371.0088
# Approximate length of one degree of latitude in kilometres.
KM_PER_DEG_LAT = 110.574
# Length of one degree of longitude at the equator in kilometres.
KM_PER_DEG_LON_EQUATOR = 111.320


class MissingPrerequisite(Exception):
    """Raised when a pipeline stage is started before an earlier one."""


def km_per_degree_lon(latitude_deg: float) -> float:
    """Length of one degree of longitude [km] at a given latitude."""
    return KM_PER_DEG_LON_EQUATOR * math.cos(math.radians(float(latitude_deg)))


def haversine_matrix(latitude_deg: Sequence[float], longitude_deg: Sequence[float]) -> np.ndarray:
    """Great-circle distance matrix [km] between all pairs of epicentres.

    Parameters
    ----------
    latitude_deg, longitude_deg : sequences of length N (degrees)

    Returns
    -------
    (N, N) array of epicentral distances in kilometres.
    """
    lat = np.radians(np.asarray(latitude_deg, dtype=float))
    lon = np.radians(np.asarray(longitude_deg, dtype=float))

    dlat = lat[:, None] - lat[None, :]
    dlon = lon[:, None] - lon[None, :]
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat)[:, None] * np.cos(lat)[None, :] * np.sin(dlon / 2.0) ** 2
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def haversine_to_point(
    latitude_deg: float,
    longitude_deg: float,
    latitude_array: Sequence[float],
    longitude_array: Sequence[float],
) -> np.ndarray:
    """Great-circle distance [km] from one point to an array of points."""
    lat0 = math.radians(float(latitude_deg))
    lon0 = math.radians(float(longitude_deg))
    lat = np.radians(np.asarray(latitude_array, dtype=float))
    lon = np.radians(np.asarray(longitude_array, dtype=float))

    a = (
        np.sin((lat - lat0) / 2.0) ** 2
        + math.cos(lat0) * np.cos(lat) * np.sin((lon - lon0) / 2.0) ** 2
    )
    return 2.0 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def project_to_km(
    latitude_deg: Sequence[float],
    longitude_deg: Sequence[float],
    reference_latitude: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Simple local equirectangular projection (good enough for <2000 km)."""
    lat = np.asarray(latitude_deg, dtype=float)
    lon = np.asarray(longitude_deg, dtype=float)
    x_km = (lon - float(np.mean(lon))) * km_per_degree_lon(reference_latitude)
    y_km = (lat - float(np.mean(lat))) * KM_PER_DEG_LAT
    return x_km, y_km


def save_json(path: Path | str, payload: Any) -> Path:
    """Write ``payload`` as indented JSON (numpy types are converted)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    def _convert(obj: Any) -> Any:
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            value = float(obj)
            return value if math.isfinite(value) else None
        if isinstance(obj, (np.bool_,)):
            return bool(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        raise TypeError(f"Object of type {type(obj)} is not JSON serialisable")

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_convert)
    return path


def load_json(path: Path | str) -> Any:
    """Read a JSON file written by :func:`save_json`."""
    with open(Path(path), "r", encoding="utf-8") as handle:
        return json.load(handle)


def run_requires(condition: bool, message: str) -> None:
    """Raise :class:`MissingPrerequisite` when ``condition`` is False."""
    if not condition:
        raise MissingPrerequisite(message)


def require_file(path: Path, hint: str) -> Path:
    """Return ``path`` if it exists, otherwise raise with a helpful message."""
    path = Path(path)
    if not path.exists():
        raise MissingPrerequisite(
            f"Required file not found:\n  {path}\n{hint}"
        )
    return path


def print_section(title: str, width: int = 62) -> None:
    """Print a clearly visible section header in the terminal."""
    print()
    print("=" * width)
    print(title.upper())
    print("=" * width)


def print_table(headers: Sequence[str], rows: Iterable[Sequence[Any]], float_fmt: str = "{:.4f}") -> None:
    """Print a simple aligned text table."""
    rows = [[_format_cell(cell, float_fmt) for cell in row] for row in rows]
    headers = [str(h) for h in headers]
    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))

    header_line = "  ".join(h.ljust(widths[i]) for i, h in enumerate(headers))
    print(header_line)
    print("-" * len(header_line))
    for row in rows:
        print("  ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)))


def _format_cell(cell: Any, float_fmt: str) -> str:
    if isinstance(cell, (float, np.floating)):
        value = float(cell)
        if not math.isfinite(value):
            return "nan"
        return float_fmt.format(value)
    return str(cell)


def format_seconds(seconds: float) -> str:
    """Human readable duration for the progress messages."""
    seconds = float(seconds)
    if seconds < 60.0:
        return f"{seconds:.1f} s"
    minutes, rest = divmod(seconds, 60.0)
    return f"{int(minutes)} min {rest:.0f} s"
