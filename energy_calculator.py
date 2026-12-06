"""
Energy and Cost Analytics Engine
--------------------------------
Dynamically calculates electricity consumption (kWh), detected waste (kWh),
financial waste in Indian Rupees (₹), savings percentages, and monthly/annual
projections from the active dataset and filters.
"""

from __future__ import annotations

from typing import Any, Dict

import numpy as np
import pandas as pd

from data_generator import LABEL_NORMAL


def calculate_kpis(
    df: pd.DataFrame,
    events_df: pd.DataFrame,
    tariff_inr: float = 8.0,
) -> Dict[str, Any]:
    """Compute core dashboard KPIs dynamically from filtered readings and events."""
    if df.empty:
        return {
            "total_kwh": 0.0,
            "total_bill_inr": 0.0,
            "wasted_kwh": 0.0,
            "wasted_cost_inr": 0.0,
            "event_count": 0,
            "saving_pct": 0.0,
            "active_days": 0,
            "monthly_savings_kwh": 0.0,
            "monthly_savings_inr": 0.0,
            "annual_savings_inr": 0.0,
            "avg_daily_kwh": 0.0,
        }

    total_kwh = float((df["load_kw"] * df["interval_hours"]).sum())
    total_bill_inr = total_kwh * tariff_inr

    wasted_kwh = float(events_df["wasted_kwh"].sum()) if not events_df.empty else 0.0
    wasted_kwh = min(wasted_kwh, total_kwh)
    wasted_cost_inr = wasted_kwh * tariff_inr
    event_count = int(len(events_df))
    saving_pct = (wasted_kwh / total_kwh * 100.0) if total_kwh > 0 else 0.0

    active_days = max(1, int(df["timestamp"].dt.date.nunique()))
    monthly_savings_kwh = (wasted_kwh / active_days) * 30.0
    monthly_savings_inr = monthly_savings_kwh * tariff_inr
    annual_savings_inr = monthly_savings_inr * 12.0
    avg_daily_kwh = total_kwh / active_days

    return {
        "total_kwh": round(total_kwh, 2),
        "total_bill_inr": round(total_bill_inr, 2),
        "wasted_kwh": round(wasted_kwh, 2),
        "wasted_cost_inr": round(wasted_cost_inr, 2),
        "event_count": event_count,
        "saving_pct": round(saving_pct, 2),
        "active_days": active_days,
        "monthly_savings_kwh": round(monthly_savings_kwh, 2),
        "monthly_savings_inr": round(monthly_savings_inr, 2),
        "annual_savings_inr": round(annual_savings_inr, 2),
        "avg_daily_kwh": round(avg_daily_kwh, 2),
    }


def summarize_by_category(
    events_df: pd.DataFrame,
    active_days: int,
    tariff_inr: float = 8.0,
) -> pd.DataFrame:
    """Aggregate detected waste events by waste category."""
    if events_df.empty:
        return pd.DataFrame(
            columns=[
                "Category",
                "Events",
                "Duration (hrs)",
                "Wasted Energy (kWh)",
                "Estimated Cost (₹)",
                "Share of Waste (%)",
                "Monthly Savings Est. (₹)",
            ]
        )

    grouped = (
        events_df.groupby("category", as_index=False)
        .agg(
            Events=("event_id", "count"),
            Duration_min=("duration_minutes", "sum"),
            Wasted_kWh=("wasted_kwh", "sum"),
        )
        .sort_values("Wasted_kWh", ascending=False)
        .reset_index(drop=True)
    )

    total_waste = max(float(grouped["Wasted_kWh"].sum()), 1e-6)
    days = max(1, active_days)

    grouped["Duration (hrs)"] = (grouped["Duration_min"] / 60.0).round(2)
    grouped["Wasted Energy (kWh)"] = grouped["Wasted_kWh"].round(2)
    grouped["Estimated Cost (₹)"] = (grouped["Wasted_kWh"] * tariff_inr).round(2)
    grouped["Share of Waste (%)"] = (grouped["Wasted_kWh"] / total_waste * 100.0).round(1)
    grouped["Monthly Savings Est. (₹)"] = (
        (grouped["Wasted_kWh"] / days) * 30.0 * tariff_inr
    ).round(2)

    return grouped.rename(columns={"category": "Category"})[
        [
            "Category",
            "Events",
            "Duration (hrs)",
            "Wasted Energy (kWh)",
            "Estimated Cost (₹)",
            "Share of Waste (%)",
            "Monthly Savings Est. (₹)",
        ]
    ]


def compute_daily_and_weekly_usage(
    df: pd.DataFrame,
    engine: str = "Hybrid AI (RF + Rules)",
    selected_categories: list[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute daily and weekly electricity consumption vs wasted energy (kWh)."""
    if df.empty:
        return pd.DataFrame(), pd.DataFrame()

    work = df.copy()
    if engine == "Random Forest":
        pred_col = "rf_pred"
    elif engine == "Rule-Based":
        pred_col = "rule_pred"
    elif engine == "Isolation Forest":
        work["iso_mapped"] = np.where(
            work["iso_anomaly"] == 1,
            np.where(work["rule_pred"] != LABEL_NORMAL, work["rule_pred"], "Standby / Phantom Load"),
            LABEL_NORMAL,
        )
        pred_col = "iso_mapped"
    else:
        pred_col = "hybrid_pred"

    is_waste = work[pred_col] != LABEL_NORMAL
    if selected_categories is not None:
        is_waste = is_waste & work[pred_col].isin(selected_categories)

    work["total_kwh"] = work["load_kw"] * work["interval_hours"]
    work["expected_kwh"] = work["expected_load_kw"] * work["interval_hours"]
    work["waste_kwh"] = np.where(
        is_waste,
        np.maximum(work["excess_load_kw"], 0.05) * work["interval_hours"],
        0.0,
    )
    work["date"] = pd.to_datetime(work["timestamp"].dt.date)
    work["week_start"] = (
        work["timestamp"].dt.to_period("W-MON").apply(lambda p: p.start_time)
    )

    daily_df = (
        work.groupby("date", as_index=False)
        .agg(
            Total_kWh=("total_kwh", "sum"),
            Expected_kWh=("expected_kwh", "sum"),
            Wasted_kWh=("waste_kwh", "sum"),
            Avg_Temp_C=("outdoor_temp_c", "mean"),
        )
    )
    for col in ("Total_kWh", "Expected_kWh", "Wasted_kWh", "Avg_Temp_C"):
        daily_df[col] = daily_df[col].round(2)

    weekly_df = (
        work.groupby("week_start", as_index=False)
        .agg(
            Total_kWh=("total_kwh", "sum"),
            Expected_kWh=("expected_kwh", "sum"),
            Wasted_kWh=("waste_kwh", "sum"),
        )
    )
    for col in ("Total_kWh", "Expected_kWh", "Wasted_kWh"):
        weekly_df[col] = weekly_df[col].round(2)
    weekly_df["Week"] = weekly_df["week_start"].dt.strftime("%b %d")

    return daily_df, weekly_df
