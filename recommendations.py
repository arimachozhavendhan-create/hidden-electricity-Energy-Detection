"""
Actionable Energy-Saving Recommendations Engine
---------------------------------------------
Generates practical, prioritized household recommendations linked to each
detected electricity-waste category and dynamically estimated monthly ₹ savings.
"""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from data_generator import (
    LABEL_AC_UNOCCUPIED,
    LABEL_FRIDGE_FAULT,
    LABEL_LIGHTS_UNOCCUPIED,
    LABEL_STANDBY,
    LABEL_WATER_PUMP,
)

RECOMMENDATION_KNOWLEDGE_BASE: Dict[str, Dict[str, Any]] = {
    LABEL_AC_UNOCCUPIED: {
        "headline": "Switch off AC when nobody is home",
        "icon": "❄️",
        "quick_tip": "Automate AC shutoff using a smart IR controller, geofencing, or a departure checklist.",
        "steps": [
            "Switch off the air conditioner 15–20 minutes before leaving home.",
            "Enable smart plug/IR blaster occupancy schedules or timer auto-off during weekday work hours (09:00–17:30).",
            "Set AC thermostat to 24–26°C with ceiling fans on to cut compressor runtime by up to 25%.",
        ],
    },
    LABEL_STANDBY: {
        "headline": "Disconnect unused standby devices",
        "icon": "🔌",
        "quick_tip": "Use master-controlled power strips to eliminate overnight phantom draw from entertainment & IT gear.",
        "steps": [
            "Turn off TVs, set-top boxes, gaming consoles, Wi-Fi extenders, and desktop PCs at the wall switch before sleep.",
            "Group chargers and home-office electronics onto a smart power strip scheduled to power down from 00:00 to 06:00.",
            "Unplug idle microwave/washing-machine standby displays when not in active use.",
        ],
    },
    LABEL_FRIDGE_FAULT: {
        "headline": "Inspect refrigerator performance",
        "icon": "🧊",
        "quick_tip": "Check door seals, condenser coils, and thermostat settings to stop continuous compressor cycling.",
        "steps": [
            "Perform a paper-strip test on door rubber gaskets to check for cold-air leaks.",
            "Vacuum dust from rear/bottom condenser coils and ensure 10 cm ventilation clearance from walls.",
            "Set fridge temperature to 3–4°C (freezer -18°C) and book technician servicing if compressor runs non-stop.",
        ],
    },
    LABEL_WATER_PUMP: {
        "headline": "Switch off the water pump after filling the tank",
        "icon": "💧",
        "quick_tip": "Install an automatic float switch or 25-minute countdown timer to prevent overflow runs.",
        "steps": [
            "Turn off the overhead-tank pump promptly once the tank fills (typically 15–30 minutes).",
            "Install an automatic water-level controller or smart timer switch with auto-shutoff.",
            "Check for stuck mechanical float valves or underground pipe leaks causing prolonged pumping.",
        ],
    },
    LABEL_LIGHTS_UNOCCUPIED: {
        "headline": "Turn off lights in empty rooms",
        "icon": "💡",
        "quick_tip": "Use motion-sensor bulbs or hallway reminders for unoccupied rooms and daytime hours.",
        "steps": [
            "Switch off bedroom, balcony, and bathroom lights when leaving rooms or stepping out.",
            "Install low-cost PIR motion sensors in corridors, washrooms, and utility areas.",
            "Maximize natural daylight during 09:00–17:00 and replace older CFL/halogen lamps with 9W LEDs.",
        ],
    },
}


def generate_recommendations(
    events_df: pd.DataFrame,
    active_days: int,
    tariff_inr: float = 8.0,
) -> List[Dict[str, Any]]:
    """
    Generate prioritized, dataset-grounded recommendations for every detected
    waste type (plus preventive guidance for zero-incident categories).
    """
    days = max(1, active_days)
    recommendations: List[Dict[str, Any]] = []

    if not events_df.empty:
        grouped = events_df.groupby("category").agg(
            event_count=("event_id", "count"),
            wasted_kwh=("wasted_kwh", "sum"),
            duration_min=("duration_minutes", "sum"),
            high_severity_count=("severity", lambda s: int((s == "High").sum())),
        )
    else:
        grouped = pd.DataFrame()

    for category, kb in RECOMMENDATION_KNOWLEDGE_BASE.items():
        if not grouped.empty and category in grouped.index:
            row = grouped.loc[category]
            ev_count = int(row["event_count"])
            wasted_kwh = float(row["wasted_kwh"])
            wasted_cost = wasted_kwh * tariff_inr
            monthly_kwh = (wasted_kwh / days) * 30.0
            monthly_inr = monthly_kwh * tariff_inr
            high_cnt = int(row["high_severity_count"])
            priority = "High" if (high_cnt > 0 or monthly_inr >= 200) else "Medium"
            status = "Detected"
        else:
            ev_count = 0
            wasted_kwh = 0.0
            wasted_cost = 0.0
            monthly_kwh = 0.0
            monthly_inr = 0.0
            priority = "Low"
            status = "Preventive"

        recommendations.append(
            {
                "category": category,
                "headline": kb["headline"],
                "icon": kb["icon"],
                "quick_tip": kb["quick_tip"],
                "steps": kb["steps"],
                "status": status,
                "priority": priority,
                "event_count": ev_count,
                "wasted_kwh": round(wasted_kwh, 2),
                "wasted_cost_inr": round(wasted_cost, 2),
                "monthly_savings_kwh": round(monthly_kwh, 2),
                "monthly_savings_inr": round(monthly_inr, 2),
            }
        )

    # Sort detected & highest-₹ savings first
    priority_rank = {"High": 0, "Medium": 1, "Low": 2}
    recommendations.sort(
        key=lambda r: (
            0 if r["status"] == "Detected" else 1,
            priority_rank.get(r["priority"], 2),
            -r["monthly_savings_inr"],
        )
    )
    return recommendations
