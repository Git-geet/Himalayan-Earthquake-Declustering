"""Module 1 - Data loading and preprocessing.

The module accepts the fixed USGS ComCat catalogue used in this project
(``data/Area_B_Earthquake_Catalogue_M3.csv``) and also tolerates the common
variations of column naming and the 10-column headerless text format used by
the original MATLAB repository.  It

* identifies the time, latitude, longitude and magnitude columns,
* converts the origin time to a single consistent UTC format,
* removes missing/invalid values and duplicate records,
* keeps only the fixed study region / time window / magnitude threshold,
* sorts the events chronologically and stores the elapsed time in days,
* writes ``data/processed_catalogue.csv`` and a JSON cleaning report.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import config
from .utils import (
    MissingPrerequisite,
    print_section,
    print_table,
    save_json,
)

# Possible column names (lower case) for each quantity we need.
COLUMN_ALIASES = {
    "time": ["time", "datetime", "date_time", "origintime", "origin_time", "event_time", "utc"],
    "date": ["date", "day_of_event"],
    "latitude": ["latitude", "lat", "epicenter_latitude", "epicentral_latitude"],
    "longitude": ["longitude", "lon", "long", "epicenter_longitude", "epicentral_longitude"],
    "magnitude": ["mag", "magnitude", "mw", "ml", "mb", "ms", "local_magnitude"],
    "depth": ["depth", "depth_km", "depthkm", "depth_km_"],
    "year": ["year", "yr"],
    "month": ["month", "mon"],
    "day": ["day", "dy"],
    "hour": ["hour", "hr"],
    "minute": ["minute", "min"],
    "second": ["second", "sec"],
}

# Column names of the headerless 10-column format of the MATLAB repository:
#   year month day hour minute second latitude longitude magnitude depth
HEADERLESS_COLUMNS = [
    "year",
    "month",
    "day",
    "hour",
    "minute",
    "second",
    "latitude",
    "longitude",
    "magnitude",
    "depth",
]


# ---------------------------------------------------------------------------
# Reading the raw file
# ---------------------------------------------------------------------------
def _normalise_header(columns: list[str]) -> list[str]:
    """Strip whitespace, byte-order marks and lower-case the column names."""
    cleaned = []
    for column in columns:
        name = str(column).replace("\ufeff", "").strip().lower()
        cleaned.append(name.replace(" ", "_"))
    return cleaned


def _looks_headerless(df: pd.DataFrame) -> bool:
    """True when the first line of the file was interpreted as a data row."""
    if df.shape[1] < 9:
        return False
    # With header=None pandas creates integer column names.
    return all(isinstance(column, (int, np.integer)) for column in df.columns)


def _read_raw(path: Path) -> tuple[pd.DataFrame, str]:
    """Read the catalogue file and return (dataframe, description of format)."""
    last_error: Exception | None = None

    # Attempt 1: file with a header row.
    try:
        df = pd.read_csv(path, comment="#")
        if df.shape[1] >= 4:
            df.columns = _normalise_header(list(df.columns))
            if any(alias in df.columns for alias in COLUMN_ALIASES["latitude"]):
                return df, "CSV with header row"
    except Exception as exc:  # noqa: BLE001 - the error is reported below
        last_error = exc

    # Attempt 2: headerless numeric file (MATLAB catalogue format).
    try:
        df = pd.read_csv(path, header=None, comment="#", sep=None, engine="python")
        if df.shape[1] == len(HEADERLESS_COLUMNS):
            df.columns = HEADERLESS_COLUMNS
            return df, "headerless 10-column format (year month day hour minute second lat lon mag depth)"
        if df.shape[1] < 4:
            raise ValueError("file has fewer than four columns")
        df.columns = _normalise_header([str(c) for c in df.columns])
        return df, "headerless numeric table with unrecognised column count"
    except Exception as exc:  # noqa: BLE001
        last_error = exc

    raise MissingPrerequisite(
        f"Could not read the catalogue file:\n  {path}\n"
        f"Last error: {last_error}\n"
        "Please make sure the file is a comma-separated text file."
    )


def _find_column(df: pd.DataFrame, kind: str) -> str | None:
    """Return the actual column name matching one of the aliases of ``kind``."""
    for alias in COLUMN_ALIASES[kind]:
        if alias in df.columns:
            return alias
    return None


# ---------------------------------------------------------------------------
# Converting to the standard internal table
# ---------------------------------------------------------------------------
def _build_datetime(df: pd.DataFrame) -> pd.Series:
    """Build a UTC, timezone-naive origin-time column."""
    time_column = _find_column(df, "time")
    date_column = _find_column(df, "date")

    if time_column is not None:
        raw = df[time_column].astype(str).str.strip()
        # Some catalogues store the date and the time in two separate columns.
        if date_column is not None:
            raw = df[date_column].astype(str).str.strip() + " " + raw
        parsed = pd.to_datetime(raw, errors="coerce", utc=True, format="mixed")
        return parsed.dt.tz_convert("UTC").dt.tz_localize(None)

    required = ["year", "month", "day"]
    if any(_find_column(df, key) is None for key in required):
        raise MissingPrerequisite(
            "No usable date/time column was found in the catalogue.\n"
            f"Columns present: {', '.join(map(str, df.columns))}\n"
            "Expected something like 'time' (ISO format) or year/month/day/hour/minute/second."
        )

    parts = {
        "year": pd.to_numeric(df[_find_column(df, "year")], errors="coerce"),
        "month": pd.to_numeric(df[_find_column(df, "month")], errors="coerce"),
        "day": pd.to_numeric(df[_find_column(df, "day")], errors="coerce"),
    }
    for key in ("hour", "minute", "second"):
        column = _find_column(df, key)
        parts[key] = pd.to_numeric(df[column], errors="coerce").fillna(0) if column else 0
    return pd.to_datetime(parts, errors="coerce")


def standardise_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename the raw columns to the internal standard names."""
    latitude_column = _find_column(df, "latitude")
    longitude_column = _find_column(df, "longitude")
    magnitude_column = _find_column(df, "magnitude")
    if latitude_column is None or longitude_column is None or magnitude_column is None:
        raise MissingPrerequisite(
            "The catalogue is missing the latitude, longitude or magnitude column.\n"
            f"Columns found: {', '.join(map(str, df.columns))}"
        )

    standard = pd.DataFrame(
        {
            "time": _build_datetime(df),
            "latitude": pd.to_numeric(df[latitude_column], errors="coerce"),
            "longitude": pd.to_numeric(df[longitude_column], errors="coerce"),
            "magnitude": pd.to_numeric(df[magnitude_column], errors="coerce"),
        }
    )

    depth_column = _find_column(df, "depth")
    if depth_column is not None:
        standard["depth_km"] = pd.to_numeric(df[depth_column], errors="coerce")
    else:
        standard["depth_km"] = np.nan

    return standard


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean_catalogue(catalogue: pd.DataFrame, verbose: bool = True) -> tuple[pd.DataFrame, dict]:
    """Apply all cleaning steps and return the cleaned table plus a report."""
    region = config.STUDY_REGION
    report: dict = {"steps": [], "initial_records": int(len(catalogue))}

    def _record(step: str, before: int, after: int, note: str = "") -> None:
        report["steps"].append(
            {"step": step, "records_before": int(before), "records_after": int(after), "note": note}
        )

    df = catalogue.copy()
    n0 = len(df)

    # 1. Missing values in the essential columns.
    df = df.dropna(subset=["time", "latitude", "longitude", "magnitude"])
    _record("Remove rows with missing time/latitude/longitude/magnitude", n0, len(df))

    # 2. Physically impossible coordinates and magnitudes.
    previous = len(df)
    df = df[
        df["latitude"].between(-90.0, 90.0)
        & df["longitude"].between(-180.0, 360.0)
        & df["magnitude"].between(-2.0, 10.0)
    ]
    # Normalise longitudes given in the 0-360 convention.
    df["longitude"] = np.where(df["longitude"] > 180.0, df["longitude"] - 360.0, df["longitude"])
    _record("Remove impossible coordinates / magnitudes", previous, len(df))

    # 3. Fixed study region.
    previous = len(df)
    df = df[
        df["latitude"].between(region["lat_min"], region["lat_max"])
        & df["longitude"].between(region["lon_min"], region["lon_max"])
    ]
    _record(
        f"Keep study region {region['lat_min']}-{region['lat_max']}N, "
        f"{region['lon_min']}-{region['lon_max']}E",
        previous,
        len(df),
    )

    # 4. Fixed time window.
    previous = len(df)
    df = df[df["time"].dt.year.between(region["year_start"], region["year_end"])]
    _record(
        f"Keep years {region['year_start']}-{region['year_end']}",
        previous,
        len(df),
    )

    # 5. Fixed magnitude threshold.
    previous = len(df)
    df = df[df["magnitude"] >= region["min_magnitude"]]
    _record(f"Keep magnitude >= {region['min_magnitude']}", previous, len(df))

    if len(df) == 0:
        raise MissingPrerequisite(
            "No earthquakes are left after cleaning.  Please check that the CSV file\n"
            "contains the study region (26-34N, 75-86E), the years 2000-2025 and M >= 3.0."
        )

    # 6. Duplicate records (same origin time to the second, epicentre to 1e-4 deg).
    previous = len(df)
    df = df.assign(
        _time_key=df["time"].dt.floor("s"),
        _lat_key=df["latitude"].round(4),
        _lon_key=df["longitude"].round(4),
        _mag_key=df["magnitude"].round(2),
    )
    df = df.drop_duplicates(subset=["_time_key", "_lat_key", "_lon_key", "_mag_key"])
    df = df.drop(columns=["_time_key", "_lat_key", "_lon_key", "_mag_key"])
    _record("Remove duplicate records", previous, len(df))

    # 7. Chronological order and derived time variables.
    df = df.sort_values("time", kind="mergesort").reset_index(drop=True)
    start_time = df["time"].min()
    df["days_since_start"] = (df["time"] - start_time).dt.total_seconds() / 86400.0
    df["year"] = df["time"].dt.year
    df["event_id"] = np.arange(1, len(df) + 1)

    df = df[
        ["event_id", "time", "days_since_start", "latitude", "longitude", "magnitude", "depth_km", "year"]
    ]

    report["final_records"] = int(len(df))
    report["removed_records"] = int(report["initial_records"] - report["final_records"])
    report["start_time"] = str(df["time"].min())
    report["end_time"] = str(df["time"].max())
    report["duration_days"] = float(df["days_since_start"].max())
    report["magnitude_min"] = float(df["magnitude"].min())
    report["magnitude_max"] = float(df["magnitude"].max())
    report["study_region"] = region

    if verbose:
        print_table(
            ["step", "before", "after"],
            [(row["step"], row["records_before"], row["records_after"]) for row in report["steps"]],
        )

    return df, report


# ---------------------------------------------------------------------------
# Public helpers used by the other modules
# ---------------------------------------------------------------------------
def load_raw_catalogue(path: Path | None = None) -> tuple[pd.DataFrame, str, Path]:
    """Load the user's CSV and return (standardised table, format, path)."""
    if path is None:
        path = config.find_catalogue_file()
    if path is None:
        raise MissingPrerequisite(
            "The earthquake catalogue was not found.\n"
            f"Please place your existing file here:\n  {config.DATA_DIR / config.CATALOGUE_FILENAME}\n"
            "Do not rename the file if you want the default paths to work."
        )

    raw, description = _read_raw(Path(path))
    standard = standardise_columns(raw)
    return standard, description, Path(path)


def run_preprocessing() -> dict:
    """Menu option 1 - load, clean and save the catalogue."""
    print_section("Module 1 - Data loading and preprocessing")
    config.ensure_directories()

    standard, description, source_path = load_raw_catalogue()
    print(f"Source file : {source_path}")
    print(f"Format      : {description}")
    print(f"Records read: {len(standard)}")

    cleaned, report = clean_catalogue(standard)
    report["source_file"] = source_path.name
    report["source_format"] = description

    config.PROCESSED_CATALOGUE_PATH.parent.mkdir(parents=True, exist_ok=True)
    cleaned.to_csv(config.PROCESSED_CATALOGUE_PATH, index=False)

    save_json(config.RESULTS_DIR / "preprocessing_summary.json", report)

    print()
    print(f"Records before cleaning : {report['initial_records']}")
    print(f"Records after cleaning  : {report['final_records']}")
    print(f"Removed                 : {report['removed_records']}")
    print(f"Time span               : {report['start_time']}  ->  {report['end_time']}")
    print(f"Magnitude range         : {report['magnitude_min']:.2f} - {report['magnitude_max']:.2f}")
    print()
    print(f"Cleaned catalogue saved to : {config.PROCESSED_CATALOGUE_PATH}")
    print(f"Cleaning report saved to   : {config.RESULTS_DIR / 'preprocessing_summary.json'}")
    return report


def load_processed_catalogue() -> pd.DataFrame:
    """Load the cleaned catalogue (raises a helpful error if missing)."""
    path = config.PROCESSED_CATALOGUE_PATH
    if not path.exists():
        raise MissingPrerequisite(
            "The cleaned catalogue does not exist yet.\n"
            "Run menu option 1 (Load and preprocess earthquake data) first."
        )
    df = pd.read_csv(path)
    df["time"] = pd.to_datetime(df["time"], errors="coerce")
    df = df.dropna(subset=["time"]).sort_values("time", kind="mergesort").reset_index(drop=True)
    if "days_since_start" not in df.columns:
        df["days_since_start"] = (df["time"] - df["time"].min()).dt.total_seconds() / 86400.0
    return df


if __name__ == "__main__":  # pragma: no cover - convenience for manual testing
    run_preprocessing()
