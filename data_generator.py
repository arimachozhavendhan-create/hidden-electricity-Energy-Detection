"""
Simulated Household Smart-Meter Dataset Generator
-------------------------------------------------
Generates a realistic 90-day, 15-minute interval (8,640 readings) simulated
household smart-meter dataset with five realistic electricity-waste scenarios.

NOTE: This dataset is purely simulated for AI/ML development and demonstration.
It is NOT actual electricity-board / utility smart-meter data.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd

# Canonical label constants shared across the application
LABEL_NORMAL = "Normal"
LABEL_AC_UNOCCUPIED = "AC Left ON (Unoccupied)"
LABEL_STANDBY = "Standby / Phantom Load"
LABEL_FRIDGE_FAULT = "Refrigerator Fault"
LABEL_WATER_PUMP = "Water Pump Left Running"
LABEL_LIGHTS_UNOCCUPIED = "Lights Left ON (Unoccupied)"

WASTE_CATEGORIES = [
    LABEL_AC_UNOCCUPIED,
    LABEL_STANDBY,
    LABEL_FRIDGE_FAULT,
    LABEL_WATER_PUMP,
    LABEL_LIGHTS_UNOCCUPIED,
]

ALL_LABELS = [LABEL_NORMAL] + WASTE_CATEGORIES

DEFAULT_DAYS = 90
INTERVAL_MINUTES = 15
READINGS_PER_DAY = 24 * 60 // INTERVAL_MINUTES  # 96
TRAIN_DAYS = 60
TEST_DAYS = 30


def _generate_occupancy_schedule(
    timestamps: pd.DatetimeIndex, rng: np.random.Generator
) -> np.ndarray:
    """Create realistic household occupancy (1 = occupied, 0 = unoccupied)."""
    n = len(timestamps)
    occupancy = np.ones(n, dtype=int)

    unique_dates = pd.Index(timestamps.date).unique()
    for day_date in unique_dates:
        day_mask = timestamps.date == day_date
        day_indices = np.where(day_mask)[0]
        is_weekend = timestamps[day_indices[0]].dayofweek >= 5

        if not is_weekend:
            # Weekday: occasional work-from-home day (~15%)
            is_wfh = rng.random() < 0.15
            if not is_wfh:
                depart_slot = int(rng.integers(33, 37))  # ~08:15 - 09:00
                return_slot = int(rng.integers(70, 76))  # ~17:30 - 19:00
                occupancy[day_indices[depart_slot:return_slot]] = 0
            else:
                # Short errand away
                errand_start = int(rng.integers(44, 52))
                occupancy[day_indices[errand_start : errand_start + 6]] = 0
        else:
            # Weekend: occasional afternoon outing (~40%) or evening outing (~20%)
            if rng.random() < 0.40:
                out_start = int(rng.integers(46, 54))  # 11:30 - 13:30
                out_end = int(rng.integers(62, 70))    # 15:30 - 17:30
                occupancy[day_indices[out_start:out_end]] = 0
            if rng.random() < 0.25:
                eve_start = int(rng.integers(74, 78))  # 18:30 - 19:30
                eve_end = int(rng.integers(84, 88))    # 21:00 - 22:00
                occupancy[day_indices[eve_start:eve_end]] = 0

    return occupancy


def _generate_temperature(
    timestamps: pd.DatetimeIndex, rng: np.random.Generator
) -> np.ndarray:
    """Simulate realistic diurnal and multi-day outdoor temperatures in Celsius."""
    n = len(timestamps)
    hours = timestamps.hour + timestamps.minute / 60.0
    day_of_series = np.arange(n) / READINGS_PER_DAY

    # Base seasonal warmth (27C - 32C) + slow weather wave + diurnal peak around 14:30
    seasonal_base = 29.0 + 2.5 * np.sin(2 * np.pi * day_of_series / 45.0)
    weather_wave = 1.8 * np.sin(2 * np.pi * day_of_series / 9.0 + 0.7)
    diurnal = 5.0 * np.sin(2 * np.pi * (hours - 8.5) / 24.0)
    noise = rng.normal(0.0, 0.45, size=n)

    temp_c = seasonal_base + weather_wave + diurnal + noise
    return np.round(np.clip(temp_c, 20.0, 42.0), 2)


def _generate_normal_load(
    timestamps: pd.DatetimeIndex,
    occupancy: np.ndarray,
    temp_c: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Simulate realistic baseline household electricity load (kW) without waste."""
    n = len(timestamps)
    hours = timestamps.hour + timestamps.minute / 60.0
    is_weekend = (timestamps.dayofweek >= 5).astype(float)

    # 1. Always-on healthy refrigerator cycling (~0.09 kW avg) + normal router/standby (0.04 kW)
    fridge_cycle = 0.09 + 0.035 * np.sin(2 * np.pi * np.arange(n) / 3.0)
    base_standby = 0.045
    load = fridge_cycle + base_standby

    # 2. Morning routine peak (06:00 - 08:45) when occupied
    morning_mask = (hours >= 6.0) & (hours < 8.75) & (occupancy == 1)
    load[morning_mask] += rng.uniform(0.18, 0.36, size=morning_mask.sum())

    # 3. Daytime occupied activity (fans, laptop, kitchen)
    day_occ_mask = (hours >= 8.75) & (hours < 17.5) & (occupancy == 1)
    load[day_occ_mask] += 0.14 + 0.10 * is_weekend[day_occ_mask] + rng.uniform(
        0.02, 0.12, size=day_occ_mask.sum()
    )

    # 4. Evening family peak (18:00 - 22:45) when occupied
    evening_mask = (hours >= 18.0) & (hours < 22.75) & (occupancy == 1)
    load[evening_mask] += rng.uniform(0.30, 0.52, size=evening_mask.sum())

    # 5. Late-night transition (22:45 - 23:45)
    late_mask = (hours >= 22.75) & (occupancy == 1)
    load[late_mask] += rng.uniform(0.08, 0.18, size=late_mask.sum())

    # 6. Normal AC usage ONLY when occupied and warm (afternoon/night comfort)
    normal_ac_mask = (
        (occupancy == 1)
        & (temp_c >= 31.0)
        & (((hours >= 13.0) & (hours < 17.0)) | ((hours >= 21.0) & (hours < 23.5)))
    )
    # Apply normal AC on ~45% of eligible warm occupied intervals in coherent 1h blocks
    for idx in range(0, n, 4):
        if normal_ac_mask[idx] and rng.random() < 0.45:
            end_idx = min(idx + 4, n)
            block_occ = occupancy[idx:end_idx] == 1
            load[idx:end_idx][block_occ] += rng.uniform(0.85, 1.15)

    # 7. Normal short morning water pump fill (15-30 min around 06:30-07:00) on ~55% of days
    unique_dates = pd.Index(timestamps.date).unique()
    for day_date in unique_dates:
        if rng.random() < 0.55:
            day_indices = np.where(timestamps.date == day_date)[0]
            slot = int(rng.integers(25, 29))  # 06:15 - 07:00
            dur = int(rng.integers(1, 3))    # 15 - 30 min (healthy fill)
            load[day_indices[slot : slot + dur]] += rng.uniform(0.68, 0.78)

    # Measurement noise
    load += rng.normal(0.0, 0.02, size=n)
    return np.clip(load, 0.08, None)


def _inject_waste_events(
    timestamps: pd.DatetimeIndex,
    load: np.ndarray,
    occupancy: np.ndarray,
    temp_c: np.ndarray,
    rng: np.random.Generator,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Inject realistic waste episodes across all 5 waste categories so both the
    training window (days 1-60) and test window (days 61-90) contain balanced,
    physically distinct events.
    """
    n = len(timestamps)
    labels = np.array([LABEL_NORMAL] * n, dtype=object)
    waste_load = load.copy()
    hours = timestamps.hour + timestamps.minute / 60.0
    unique_dates = pd.Index(timestamps.date).unique()

    def _can_place(indices: np.ndarray) -> bool:
        return bool(np.all(labels[indices] == LABEL_NORMAL))

    # Helper to inject events within each 30-day block so train & test are well represented
    for day_idx, day_date in enumerate(unique_dates):
        day_slots = np.where(timestamps.date == day_date)[0]

        # 1. AC Left ON while nobody is at home (~24% of days)
        if rng.random() < 0.24:
            unocc_warm = day_slots[
                (occupancy[day_slots] == 0)
                & (temp_c[day_slots] >= 28.0)
                & (hours[day_slots] >= 9.0)
                & (hours[day_slots] <= 17.0)
            ]
            if len(unocc_warm) >= 8:
                dur = int(rng.integers(6, min(15, len(unocc_warm) + 1)))
                start_pos = int(rng.integers(0, len(unocc_warm) - dur + 1))
                target = unocc_warm[start_pos : start_pos + dur]
                # Require contiguous slots
                if np.all(np.diff(target) == 1) and _can_place(target):
                    waste_load[target] += rng.uniform(1.25, 1.55, size=len(target))
                    labels[target] = LABEL_AC_UNOCCUPIED

        # 2. Water Pump Left Running unnecessarily (~22% of days)
        if rng.random() < 0.22:
            # Morning overflow (07:15 - 10:30) or evening overflow (17:30 - 20:30)
            if rng.random() < 0.65:
                start_slot = int(rng.integers(29, 38))
            else:
                start_slot = int(rng.integers(70, 78))
            dur = int(rng.integers(5, 10))  # 1.25 to 2.25 hours continuous
            target = day_slots[start_slot : start_slot + dur]
            if len(target) == dur and _can_place(target):
                waste_load[target] += rng.uniform(0.75, 0.90, size=dur)
                labels[target] = LABEL_WATER_PUMP

        # 3. Refrigerator Fault / High Compressor Usage (~18% of days, 3-7h episodes)
        if rng.random() < 0.18:
            # Often manifests clearly during stable/night/early-morning or mid-day hours
            start_slot = int(rng.integers(4, 72))
            dur = int(rng.integers(12, 24))  # 3 to 6 hours
            target = day_slots[start_slot : min(start_slot + dur, len(day_slots))]
            if len(target) >= 10 and _can_place(target):
                waste_load[target] += rng.uniform(0.32, 0.44, size=len(target))
                labels[target] = LABEL_FRIDGE_FAULT

        # 4. Standby / Phantom Load (~28% of days, predominantly 00:00 - 05:30 night creep)
        # Include deliberate multi-day gradual night-time increase episodes for EWMA/CUSUM
        is_creep_window = (20 <= day_idx <= 25) or (68 <= day_idx <= 74)
        if is_creep_window or (rng.random() < 0.24):
            night_slots = day_slots[(hours[day_slots] >= 0.0) & (hours[day_slots] < 5.5)]
            if len(night_slots) >= 12:
                dur = int(rng.integers(12, len(night_slots) + 1))
                start_pos = int(rng.integers(0, len(night_slots) - dur + 1))
                target = night_slots[start_pos : start_pos + dur]
                if _can_place(target):
                    creep_bonus = 0.04 if is_creep_window else 0.0
                    waste_load[target] += (
                        rng.uniform(0.14, 0.22, size=len(target)) + creep_bonus
                    )
                    labels[target] = LABEL_STANDBY

        # 5. Lights Left ON when nobody is at home (~26% of days)
        if rng.random() < 0.26:
            unocc_slots = day_slots[
                (occupancy[day_slots] == 0)
                & (hours[day_slots] >= 9.0)
                & (hours[day_slots] <= 22.0)
            ]
            if len(unocc_slots) >= 5:
                dur = int(rng.integers(4, min(11, len(unocc_slots) + 1)))
                start_pos = int(rng.integers(0, len(unocc_slots) - dur + 1))
                target = unocc_slots[start_pos : start_pos + dur]
                if np.all(np.diff(target) == 1) and _can_place(target):
                    waste_load[target] += rng.uniform(0.16, 0.28, size=len(target))
                    labels[target] = LABEL_LIGHTS_UNOCCUPIED

    return np.round(waste_load, 4), labels


def generate_simulated_dataset(
    start_date: str = "2026-01-01 00:00:00",
    days: int = DEFAULT_DAYS,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Generate a simulated household smart-meter DataFrame.

    Parameters
    ----------
    start_date : str
        Starting timestamp for the 15-minute series.
    days : int
        Number of days to generate (default 90 days -> 8,640 readings).
    seed : int
        Random seed for reproducibility.

    Returns
    -------
    pd.DataFrame
        Columns: timestamp, load_kw, outdoor_temp_c, occupancy, waste_label, is_simulated
    """
    rng = np.random.default_rng(seed)
    total_periods = days * READINGS_PER_DAY
    timestamps = pd.date_range(start=start_date, periods=total_periods, freq="15min")

    occupancy = _generate_occupancy_schedule(timestamps, rng)
    temp_c = _generate_temperature(timestamps, rng)
    normal_load = _generate_normal_load(timestamps, occupancy, temp_c, rng)
    final_load, waste_labels = _inject_waste_events(
        timestamps, normal_load, occupancy, temp_c, rng
    )

    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "load_kw": final_load,
            "outdoor_temp_c": temp_c,
            "occupancy": occupancy,
            "waste_label": waste_labels,
        }
    )
    return df


def save_sample_dataset(
    output_path: str | Path = "data/sample_energy_data.csv",
    days: int = DEFAULT_DAYS,
    seed: int = 42,
) -> Path:
    """Generate and persist the simulated sample smart-meter dataset to CSV."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df = generate_simulated_dataset(days=days, seed=seed)
    df.to_csv(path, index=False)
    return path


if __name__ == "__main__":
    saved_path = save_sample_dataset(
        Path(__file__).resolve().parent / "data" / "sample_energy_data.csv"
    )
    df_out = pd.read_csv(saved_path)
    total_kwh = (df_out["load_kw"] * 0.25).sum()
    print(f"Saved simulated dataset to {saved_path}")
    print(f"Shape: {df_out.shape}, Total Energy: {total_kwh:.1f} kWh")
    print("Label distribution:")
    print(df_out["waste_label"].value_counts())
