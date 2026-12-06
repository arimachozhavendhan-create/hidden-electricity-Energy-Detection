"""
Data Loading, Validation, Cleaning, and Chronological Splitting
--------------------------------------------------------------
Handles both the simulated sample dataset and user-uploaded smart-meter CSVs,
providing clear validation errors and metadata distinguishing simulated vs
real/custom uploaded data.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd

from data_generator import ALL_LABELS, LABEL_NORMAL

COLUMN_ALIASES: Dict[str, List[str]] = {
    "timestamp": ["timestamp", "datetime", "date_time", "time", "date", "ts"],
    "load_kw": [
        "load_kw",
        "power_kw",
        "electricity_load",
        "load",
        "kw",
        "usage_kw",
        "consumption_kw",
    ],
    "outdoor_temp_c": [
        "outdoor_temp_c",
        "temperature",
        "temp_c",
        "temp",
        "outdoor_temp",
        "ambient_temp",
    ],
    "occupancy": [
        "occupancy",
        "occupied",
        "is_occupied",
        "home_occupied",
        "occupancy_status",
    ],
    "waste_label": [
        "waste_label",
        "label",
        "waste_category",
        "category",
        "ground_truth",
    ],
}

LABEL_NORMALIZATION_MAP = {
    "normal": LABEL_NORMAL,
    "none": LABEL_NORMAL,
    "no waste": LABEL_NORMAL,
    "0": LABEL_NORMAL,
    "ac left on while nobody is at home": "AC Left ON (Unoccupied)",
    "ac left on (unoccupied)": "AC Left ON (Unoccupied)",
    "ac_unoccupied": "AC Left ON (Unoccupied)",
    "standby or phantom electricity consumption": "Standby / Phantom Load",
    "standby / phantom load": "Standby / Phantom Load",
    "standby": "Standby / Phantom Load",
    "phantom load": "Standby / Phantom Load",
    "refrigerator fault or unusually high compressor usage": "Refrigerator Fault",
    "refrigerator fault": "Refrigerator Fault",
    "fridge fault": "Refrigerator Fault",
    "water pump left running unnecessarily": "Water Pump Left Running",
    "water pump left running": "Water Pump Left Running",
    "water pump": "Water Pump Left Running",
    "lights left on when nobody is at home": "Lights Left ON (Unoccupied)",
    "lights left on (unoccupied)": "Lights Left ON (Unoccupied)",
    "lights left on": "Lights Left ON (Unoccupied)",
}


@dataclass
class ValidationResult:
    is_valid: bool
    df: Optional[pd.DataFrame] = None
    errors: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)


def _match_columns(raw_columns: List[str]) -> Dict[str, str]:
    """Map canonical column names to actual columns found in the CSV."""
    lowered = {col.strip().lower().replace(" ", "_"): col for col in raw_columns}
    mapping: Dict[str, str] = {}
    for canonical, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            if alias in lowered:
                mapping[canonical] = lowered[alias]
                break
    return mapping


def _parse_occupancy(series: pd.Series) -> pd.Series:
    """Convert numeric or text occupancy values into 0/1 integers."""
    if pd.api.types.is_numeric_dtype(series):
        return (series.fillna(1) > 0).astype(int)

    mapped = (
        series.astype(str)
        .str.strip()
        .str.lower()
        .map(
            {
                "1": 1,
                "true": 1,
                "yes": 1,
                "home": 1,
                "occupied": 1,
                "present": 1,
                "0": 0,
                "false": 0,
                "no": 0,
                "away": 0,
                "unoccupied": 0,
                "empty": 0,
            }
        )
    )
    return mapped.fillna(1).astype(int)


def load_and_validate_csv(
    source: Union[str, Path, IO[bytes], IO[str]],
    is_simulated: bool = False,
    source_name: str = "Uploaded CSV",
) -> ValidationResult:
    """
    Load a smart-meter CSV file, validate schema & data quality, clean anomalies,
    and return a structured ValidationResult.
    """
    errors: List[str] = []
    warnings: List[str] = []

    try:
        raw_df = pd.read_csv(source)
    except UnicodeDecodeError:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            raw_df = pd.read_csv(source, encoding="latin-1")
            warnings.append("File decoded using latin-1 fallback encoding.")
        except Exception as exc:
            return ValidationResult(
                is_valid=False,
                errors=[f"Could not decode CSV file: {exc}"],
            )
    except Exception as exc:
        return ValidationResult(
            is_valid=False,
            errors=[f"Failed to read CSV file: {exc}"],
        )

    if raw_df.empty:
        return ValidationResult(
            is_valid=False,
            errors=["The CSV file is empty. Please upload a file with smart-meter readings."],
        )

    col_map = _match_columns(list(raw_df.columns))
    missing_required = [c for c in ("timestamp", "load_kw") if c not in col_map]
    if missing_required:
        return ValidationResult(
            is_valid=False,
            errors=[
                f"Missing required column(s): {', '.join(missing_required)}. "
                f"Found columns: {', '.join(map(str, raw_df.columns))}. "
                "Required columns are `timestamp` and `load_kw` "
                "(optional: `outdoor_temp_c`, `occupancy`, `waste_label`)."
            ],
        )

    df = pd.DataFrame()
    df["timestamp"] = pd.to_datetime(raw_df[col_map["timestamp"]], errors="coerce")
    bad_ts_count = int(df["timestamp"].isna().sum())
    if bad_ts_count == len(df):
        return ValidationResult(
            is_valid=False,
            errors=[
                f"Column '{col_map['timestamp']}' could not be parsed as timestamps. "
                "Expected ISO format such as '2026-01-01 00:15:00'."
            ],
        )
    if bad_ts_count > 0:
        warnings.append(f"Dropped {bad_ts_count} row(s) with invalid timestamps.")

    df["load_kw"] = pd.to_numeric(raw_df[col_map["load_kw"]], errors="coerce")
    bad_load_count = int(df["load_kw"].isna().sum())
    if bad_load_count == len(df):
        return ValidationResult(
            is_valid=False,
            errors=[f"Column '{col_map['load_kw']}' contains no valid numeric load values."],
        )
    if bad_load_count > 0:
        warnings.append(
            f"Interpolated/dropped {bad_load_count} missing or non-numeric `load_kw` value(s)."
        )

    # Optional outdoor temperature
    has_temperature = "outdoor_temp_c" in col_map
    if has_temperature:
        df["outdoor_temp_c"] = pd.to_numeric(
            raw_df[col_map["outdoor_temp_c"]], errors="coerce"
        )
        if df["outdoor_temp_c"].isna().all():
            has_temperature = False
            df["outdoor_temp_c"] = 29.0
            warnings.append(
                "Temperature column had no valid numbers; using neutral 29.0°C fallback."
            )
    else:
        # Diurnal placeholder temperature if real utility meter CSV lacks weather column
        hours = df["timestamp"].dt.hour.fillna(12)
        df["outdoor_temp_c"] = np.round(
            28.5 + 4.0 * np.sin(2 * np.pi * (hours - 8.5) / 24.0), 2
        )
        warnings.append(
            "No `outdoor_temp_c` column provided — estimated diurnal ambient profile for modeling."
        )

    # Optional occupancy
    has_occupancy = "occupancy" in col_map
    if has_occupancy:
        df["occupancy"] = _parse_occupancy(raw_df[col_map["occupancy"]])
    else:
        hours = df["timestamp"].dt.hour.fillna(12)
        is_weekday = df["timestamp"].dt.dayofweek.fillna(0) < 5
        away_mask = is_weekday & (hours >= 9) & (hours < 18)
        df["occupancy"] = np.where(away_mask, 0, 1).astype(int)
        warnings.append(
            "No `occupancy` column provided — inferred typical weekday 09:00–18:00 away schedule."
        )

    # Optional ground-truth waste label
    has_ground_truth = "waste_label" in col_map
    if has_ground_truth:
        raw_labels = raw_df[col_map["waste_label"]].fillna(LABEL_NORMAL).astype(str).str.strip()
        df["waste_label"] = raw_labels.apply(
            lambda val: LABEL_NORMALIZATION_MAP.get(val.lower(), val)
        )
        unknown_labels = set(df["waste_label"].unique()) - set(ALL_LABELS)
        if unknown_labels:
            warnings.append(
                f"Unrecognized label(s) normalized or preserved: {', '.join(sorted(unknown_labels))}."
            )

    # Drop rows with NaT timestamps, sort chronologically, deduplicate
    df = df.dropna(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)

    if len(df) < 24:
        return ValidationResult(
            is_valid=False,
            errors=[
                f"Dataset has only {len(df)} valid rows. At least 24 readings are required "
                "for baseline profiling and anomaly detection."
            ],
        )

    neg_count = int((df["load_kw"] < 0).sum())
    if neg_count > 0:
        warnings.append(f"Clipped {neg_count} negative `load_kw` reading(s) to 0.0 kW.")
        df["load_kw"] = df["load_kw"].clip(lower=0.0)

    df["load_kw"] = df["load_kw"].interpolate(method="linear").bfill().ffill()
    df["outdoor_temp_c"] = df["outdoor_temp_c"].interpolate(method="linear").bfill().ffill()

    dup_count = int(df["timestamp"].duplicated().sum())
    if dup_count > 0:
        agg_dict: Dict[str, Any] = {
            "load_kw": "mean",
            "outdoor_temp_c": "mean",
            "occupancy": "max",
        }
        if has_ground_truth:
            agg_dict["waste_label"] = "first"
        df = df.groupby("timestamp", as_index=False).agg(agg_dict)
        warnings.append(f"Aggregated {dup_count} duplicate timestamp(s).")

    # Compute interval duration in hours dynamically (default 0.25h for 15-min intervals)
    diffs_hours = df["timestamp"].diff().dt.total_seconds() / 3600.0
    valid_diffs = diffs_hours[(diffs_hours > 0) & (diffs_hours <= 4.0)]
    median_interval_hours = float(valid_diffs.median()) if not valid_diffs.empty else 0.25
    df["interval_hours"] = diffs_hours.fillna(median_interval_hours).clip(
        lower=0.01, upper=max(median_interval_hours * 2.0, 1.0)
    )
    # Keep clean constant interval if series is regular
    if not valid_diffs.empty and valid_diffs.std() < 1e-4:
        df["interval_hours"] = median_interval_hours

    total_days = max(
        1,
        int((df["timestamp"].iloc[-1] - df["timestamp"].iloc[0]).total_seconds() // 86400) + 1,
    )

    metadata = {
        "is_simulated": is_simulated,
        "source_name": source_name,
        "row_count": len(df),
        "total_days": total_days,
        "start_time": df["timestamp"].iloc[0],
        "end_time": df["timestamp"].iloc[-1],
        "median_interval_minutes": round(median_interval_hours * 60.0, 1),
        "has_temperature": has_temperature,
        "has_occupancy": has_occupancy,
        "has_ground_truth": has_ground_truth,
    }

    return ValidationResult(
        is_valid=True,
        df=df,
        errors=errors,
        warnings=warnings,
        metadata=metadata,
    )


def chronological_split(
    df: pd.DataFrame, train_days: int = 60
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]:
    """
    Split dataset chronologically into training and testing segments.
    Uses first `train_days` days when dataset spans >= 75 days (default 60/30 split
    for 90-day data), otherwise falls back to a 2/3 chronological split.
    """
    df_sorted = df.sort_values("timestamp").reset_index(drop=True)
    start_ts = df_sorted["timestamp"].iloc[0]
    end_ts = df_sorted["timestamp"].iloc[-1]
    span_days = (end_ts - start_ts).total_seconds() / 86400.0

    if span_days >= 75:
        cutoff_ts = start_ts + pd.Timedelta(days=train_days)
        train_df = df_sorted[df_sorted["timestamp"] < cutoff_ts].copy()
        test_df = df_sorted[df_sorted["timestamp"] >= cutoff_ts].copy()
    else:
        split_idx = max(1, int(len(df_sorted) * (2.0 / 3.0)))
        train_df = df_sorted.iloc[:split_idx].copy()
        test_df = df_sorted.iloc[split_idx:].copy()

    if test_df.empty:
        split_idx = max(1, int(len(df_sorted) * (2.0 / 3.0)))
        train_df = df_sorted.iloc[:split_idx].copy()
        test_df = df_sorted.iloc[split_idx:].copy()

    split_info = {
        "train_rows": len(train_df),
        "test_rows": len(test_df),
        "train_start": train_df["timestamp"].iloc[0],
        "train_end": train_df["timestamp"].iloc[-1],
        "test_start": test_df["timestamp"].iloc[0],
        "test_end": test_df["timestamp"].iloc[-1],
    }
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True), split_info
