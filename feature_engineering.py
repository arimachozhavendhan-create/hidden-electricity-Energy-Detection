"""
Feature Engineering, Expected-Load Profiling, and Night-Time EWMA/CUSUM
------------------------------------------------------------------------
Extracts temporal, contextual, rolling, expected-load, and statistical drift
features (EWMA & CUSUM) from smart-meter time series.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

from data_generator import LABEL_NORMAL

MODEL_FEATURE_COLUMNS: List[str] = [
    "load_kw",
    "expected_load_kw",
    "excess_load_kw",
    "signed_diff_kw",
    "load_ratio",
    "outdoor_temp_c",
    "occupancy",
    "hour",
    "is_weekend",
    "is_night",
    "hour_sin",
    "hour_cos",
    "rolling_mean_1h",
    "rolling_std_1h",
    "rolling_mean_3h",
    "rolling_min_6h",
    "rolling_excess_1h",
    "rolling_excess_3h",
    "consecutive_excess_steps",
    "temp_unoccupied_interaction",
    "ewma_night_z",
    "cusum_night_s",
    "night_drift_flag",
]


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add calendar, cyclical time-of-day, and occupancy-context features."""
    out = df.copy()
    ts = out["timestamp"]
    out["hour"] = ts.dt.hour
    out["minute"] = ts.dt.minute
    out["slot_of_day"] = out["hour"] * 4 + (out["minute"] // 15)
    out["day_of_week"] = ts.dt.dayofweek
    out["day_name"] = ts.dt.day_name()
    out["date"] = ts.dt.date
    out["is_weekend"] = (out["day_of_week"] >= 5).astype(int)
    out["is_night"] = ((out["hour"] >= 0) & (out["hour"] < 6)).astype(int)

    fractional_hour = out["hour"] + out["minute"] / 60.0
    out["hour_sin"] = np.sin(2 * np.pi * fractional_hour / 24.0)
    out["hour_cos"] = np.cos(2 * np.pi * fractional_hour / 24.0)
    return out


class ExpectedLoadProfiler:
    """
    Learns the household's expected electricity load profile by
    (slot_of_day, is_weekend, occupancy) from training data.
    """

    def __init__(self) -> None:
        self.profile_3way: Dict[Tuple[int, int, int], float] = {}
        self.profile_2way: Dict[Tuple[int, int], float] = {}
        self.profile_1way: Dict[int, float] = {}
        self.global_baseline: float = 0.2

    def fit(self, train_df: pd.DataFrame) -> "ExpectedLoadProfiler":
        df = add_calendar_features(train_df) if "slot_of_day" not in train_df.columns else train_df

        # When ground-truth labels exist, fit baseline strictly on Normal intervals.
        # For unlabeled data, use the lower-trimmed median (40th percentile) to resist waste spikes.
        if "waste_label" in df.columns and (df["waste_label"] == LABEL_NORMAL).any():
            base_df = df[df["waste_label"] == LABEL_NORMAL]
            agg_fn = "mean"
        else:
            base_df = df
            agg_fn = lambda s: float(np.percentile(s, 40))

        self.profile_3way = (
            base_df.groupby(["slot_of_day", "is_weekend", "occupancy"])["load_kw"]
            .agg(agg_fn)
            .to_dict()
        )
        self.profile_2way = (
            base_df.groupby(["slot_of_day", "is_weekend"])["load_kw"]
            .agg(agg_fn)
            .to_dict()
        )
        self.profile_1way = (
            base_df.groupby("slot_of_day")["load_kw"].agg(agg_fn).to_dict()
        )
        self.global_baseline = float(base_df["load_kw"].median())
        return self

    def transform(self, df: pd.DataFrame) -> pd.Series:
        work = add_calendar_features(df) if "slot_of_day" not in df.columns else df
        expected = []
        for slot, wknd, occ in zip(
            work["slot_of_day"], work["is_weekend"], work["occupancy"]
        ):
            val = self.profile_3way.get((int(slot), int(wknd), int(occ)))
            if val is None:
                val = self.profile_2way.get((int(slot), int(wknd)))
            if val is None:
                val = self.profile_1way.get(int(slot), self.global_baseline)
            expected.append(float(val))
        return pd.Series(expected, index=df.index, name="expected_load_kw")


def compute_night_ewma_cusum(
    df: pd.DataFrame,
    train_len: int,
    ewma_lambda: float = 0.25,
    ewma_l: float = 2.4,
    cusum_k_sigma: float = 0.5,
    cusum_h_sigma: float = 4.0,
) -> pd.DataFrame:
    """
    Apply EWMA and one-sided upper CUSUM to night-time (00:00 - 05:45) readings
    to detect slow increases in night-time base load (e.g., standby creep or
    refrigerator compressor degradation).
    """
    out = df.copy()
    night_mask = (out["hour"] >= 0) & (out["hour"] < 6)
    train_slice = out.iloc[:train_len]
    train_night = train_slice[(train_slice["hour"] >= 0) & (train_slice["hour"] < 6)]

    if "waste_label" in train_night.columns and (train_night["waste_label"] == LABEL_NORMAL).any():
        baseline_series = train_night.loc[
            train_night["waste_label"] == LABEL_NORMAL, "load_kw"
        ]
    else:
        # Robust lower 65% of night-time training readings as clean baseline reference
        q65 = train_night["load_kw"].quantile(0.65) if not train_night.empty else out["load_kw"].quantile(0.35)
        baseline_series = (
            train_night.loc[train_night["load_kw"] <= q65, "load_kw"]
            if not train_night.empty
            else out["load_kw"]
        )

    mu_0 = float(baseline_series.mean()) if not baseline_series.empty else 0.14
    sigma_0 = float(baseline_series.std(ddof=1)) if len(baseline_series) > 1 else 0.03
    sigma_0 = max(sigma_0, 0.02)

    ewma_ucl = mu_0 + ewma_l * sigma_0 * np.sqrt(ewma_lambda / (2.0 - ewma_lambda))
    k_val = cusum_k_sigma * sigma_0
    h_val = cusum_h_sigma * sigma_0

    n = len(out)
    ewma_z = np.full(n, mu_0, dtype=float)
    cusum_s = np.zeros(n, dtype=float)
    ewma_alert = np.zeros(n, dtype=int)
    cusum_alert = np.zeros(n, dtype=int)

    z_prev = mu_0
    s_prev = 0.0
    loads = out["load_kw"].to_numpy()
    is_night_arr = night_mask.to_numpy()

    for i in range(n):
        if is_night_arr[i]:
            x_t = loads[i]
            z_prev = ewma_lambda * x_t + (1.0 - ewma_lambda) * z_prev
            s_prev = max(0.0, s_prev + (x_t - mu_0 - k_val))
            # Soft decay cap so single old spikes don't saturate forever
            s_prev = min(s_prev, h_val * 3.0)
            ewma_alert[i] = int(z_prev > ewma_ucl)
            cusum_alert[i] = int(s_prev > h_val)
        else:
            # Gently decay CUSUM across daytime normal operation while preserving multi-night drift memory
            s_prev = max(0.0, s_prev * 0.85)
        ewma_z[i] = z_prev
        cusum_s[i] = s_prev

    out["night_baseline_mu"] = mu_0
    out["night_ewma_ucl"] = ewma_ucl
    out["night_cusum_h"] = h_val
    out["ewma_night_z"] = np.round(ewma_z, 4)
    out["cusum_night_s"] = np.round(cusum_s, 4)
    out["ewma_alert"] = ewma_alert
    out["cusum_alert"] = cusum_alert
    out["night_drift_flag"] = ((ewma_alert == 1) | (cusum_alert == 1)).astype(int)
    return out


def engineer_features(
    df: pd.DataFrame,
    profiler: ExpectedLoadProfiler,
    train_len: int,
) -> pd.DataFrame:
    """
    Build the complete feature matrix on the chronological DataFrame without
    leaking future test statistics into training baseline expectations.
    """
    out = add_calendar_features(df)
    out["expected_load_kw"] = profiler.transform(out).round(4)
    out["signed_diff_kw"] = (out["load_kw"] - out["expected_load_kw"]).round(4)
    out["excess_load_kw"] = np.maximum(0.0, out["signed_diff_kw"]).round(4)
    out["load_ratio"] = (
        out["load_kw"] / np.maximum(out["expected_load_kw"], 0.05)
    ).round(4)

    # Rolling contextual window features (15-min steps -> 4 = 1h, 12 = 3h, 24 = 6h)
    out["rolling_mean_1h"] = (
        out["load_kw"].rolling(window=4, min_periods=1).mean().round(4)
    )
    out["rolling_std_1h"] = (
        out["load_kw"].rolling(window=4, min_periods=1).std().fillna(0.0).round(4)
    )
    out["rolling_mean_3h"] = (
        out["load_kw"].rolling(window=12, min_periods=1).mean().round(4)
    )
    out["rolling_min_6h"] = (
        out["load_kw"].rolling(window=24, min_periods=1).min().round(4)
    )
    out["rolling_excess_1h"] = (
        out["excess_load_kw"].rolling(window=4, min_periods=1).mean().round(4)
    )
    out["rolling_excess_3h"] = (
        out["excess_load_kw"].rolling(window=12, min_periods=1).mean().round(4)
    )

    # Consecutive excess duration counter (key signal for pump overflow vs normal pump)
    excess_active = (out["excess_load_kw"] > 0.11).astype(int).to_numpy()
    consec = np.zeros(len(out), dtype=int)
    run = 0
    for idx, flag in enumerate(excess_active):
        run = run + 1 if flag else 0
        consec[idx] = run
    out["consecutive_excess_steps"] = consec

    out["temp_unoccupied_interaction"] = (
        out["outdoor_temp_c"] * (1 - out["occupancy"])
    ).round(3)

    out = compute_night_ewma_cusum(out, train_len=train_len)
    return out
