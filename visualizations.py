"""
Interactive & Publication-Ready Visualizations (Architectural Type System Theme)
------------------------------------------------------------------------------
Uses Plotly and Matplotlib styled on pure black (#000000) with crisp white
(#FFFFFF) typography, 0.5px hairline grids, and functional Indigo (#6366f1)
accents. All data logic remains unchanged.
"""

from __future__ import annotations

from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from data_generator import (
    LABEL_AC_UNOCCUPIED,
    LABEL_FRIDGE_FAULT,
    LABEL_LIGHTS_UNOCCUPIED,
    LABEL_NORMAL,
    LABEL_STANDBY,
    LABEL_WATER_PUMP,
)

# Monochrome + Indigo (#6366f1) + high-contrast architectural tones
CATEGORY_COLORS: Dict[str, str] = {
    LABEL_NORMAL: "#FFFFFF",
    LABEL_AC_UNOCCUPIED: "#6366f1",
    LABEL_STANDBY: "#A5B4FC",
    LABEL_FRIDGE_FAULT: "#E2E8F0",
    LABEL_WATER_PUMP: "#818CF8",
    LABEL_LIGHTS_UNOCCUPIED: "#94A3B8",
}

PLOTLY_TEMPLATE = "plotly_dark"

ARCH_LAYOUT = dict(
    template=PLOTLY_TEMPLATE,
    paper_bgcolor="#000000",
    plot_bgcolor="#000000",
    font=dict(family="JetBrains Mono, Inter, monospace", color="#FFFFFF", size=11),
    xaxis=dict(
        gridcolor="rgba(255, 255, 255, 0.10)",
        gridwidth=0.5,
        zerolinecolor="rgba(255, 255, 255, 0.20)",
        linecolor="rgba(255, 255, 255, 0.15)",
        linewidth=0.5,
    ),
    yaxis=dict(
        gridcolor="rgba(255, 255, 255, 0.10)",
        gridwidth=0.5,
        zerolinecolor="rgba(255, 255, 255, 0.20)",
        linecolor="rgba(255, 255, 255, 0.15)",
        linewidth=0.5,
    ),
)


def _apply_arch_style(fig: go.Figure, title: str, height: int = 380) -> go.Figure:
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        paper_bgcolor="#000000",
        plot_bgcolor="#000000",
        font=dict(family="JetBrains Mono, Inter, monospace", color="#FFFFFF", size=11),
        title=dict(
            text=title.upper(),
            font=dict(family="Inter Tight, Inter, sans-serif", size=15, color="#FFFFFF"),
            x=0.0,
        ),
        height=height,
        margin=dict(l=16, r=16, t=58, b=24),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            bgcolor="rgba(0,0,0,0)",
            font=dict(size=10, color="rgba(255,255,255,0.75)"),
        ),
    )
    fig.update_xaxes(
        gridcolor="rgba(255, 255, 255, 0.08)",
        zerolinecolor="rgba(255, 255, 255, 0.15)",
        linecolor="rgba(255, 255, 255, 0.15)",
    )
    fig.update_yaxes(
        gridcolor="rgba(255, 255, 255, 0.08)",
        zerolinecolor="rgba(255, 255, 255, 0.15)",
        linecolor="rgba(255, 255, 255, 0.15)",
    )
    return fig


def plot_load_monitoring(
    df: pd.DataFrame,
    engine: str = "Hybrid AI (RF + Rules)",
    selected_categories: Optional[List[str]] = None,
) -> go.Figure:
    """
    Interactive chart comparing Actual Load vs Expected Load with unusual
    detected waste points highlighted by category.
    """
    if df.empty:
        fig = go.Figure()
        return _apply_arch_style(fig, "NO_READINGS_AVAILABLE", height=360)

    work = df.copy()
    if engine == "Random Forest":
        pred_col = "rf_pred"
    elif engine == "Rule-Based":
        pred_col = "rule_pred"
    elif engine == "Isolation Forest":
        work["iso_mapped"] = np.where(
            work["iso_anomaly"] == 1,
            np.where(work["rule_pred"] != LABEL_NORMAL, work["rule_pred"], LABEL_STANDBY),
            LABEL_NORMAL,
        )
        pred_col = "iso_mapped"
    else:
        pred_col = "hybrid_pred"

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=work["timestamp"],
            y=work["expected_load_kw"],
            name="EXPECTED_LOAD_KW",
            mode="lines",
            line=dict(color="rgba(255, 255, 255, 0.45)", width=1.2, dash="dash"),
            hovertemplate="%{x|%b %d %H:%M}<br>Expected: %{y:.2f} kW<extra></extra>",
        )
    )

    fig.add_trace(
        go.Scatter(
            x=work["timestamp"],
            y=work["load_kw"],
            name="ACTUAL_LOAD_KW",
            mode="lines",
            line=dict(color="#FFFFFF", width=1.6),
            fill="tonexty",
            fillcolor="rgba(255, 255, 255, 0.05)",
            hovertemplate="%{x|%b %d %H:%M}<br>Actual: %{y:.2f} kW<extra></extra>",
        )
    )

    waste_mask = work[pred_col] != LABEL_NORMAL
    if selected_categories is not None:
        waste_mask = waste_mask & work[pred_col].isin(selected_categories)

    waste_df = work[waste_mask]
    if not waste_df.empty:
        for cat, grp in waste_df.groupby(pred_col):
            fig.add_trace(
                go.Scatter(
                    x=grp["timestamp"],
                    y=grp["load_kw"],
                    name=str(cat).upper().replace(" ", "_"),
                    mode="markers",
                    marker=dict(
                        color=CATEGORY_COLORS.get(str(cat), "#6366f1"),
                        size=7,
                        symbol="square",
                        line=dict(color="#000000", width=0.8),
                    ),
                    customdata=np.stack(
                        [grp["expected_load_kw"], grp["excess_load_kw"], grp["occupancy"]],
                        axis=-1,
                    ),
                    hovertemplate=(
                        "<b>%{fullData.name}</b><br>"
                        "%{x|%b %d %H:%M}<br>"
                        "Actual: %{y:.2f} kW<br>"
                        "Expected: %{customdata[0]:.2f} kW<br>"
                        "Excess: +%{customdata[1]:.2f} kW<br>"
                        "Occupancy: %{customdata[2]}<extra></extra>"
                    ),
                )
            )

    _apply_arch_style(
        fig, "ACTUAL_VS_EXPECTED_LOAD_PROFILE", height=440
    )
    fig.update_layout(
        xaxis_title="TIMESTAMP",
        yaxis_title="LOAD (KW)",
        hovermode="x unified",
    )
    return fig


def plot_daily_and_weekly_usage(
    daily_df: pd.DataFrame, weekly_df: pd.DataFrame
) -> tuple[go.Figure, go.Figure]:
    """Build Daily and Weekly electricity consumption & waste bar charts."""
    fig_daily = go.Figure()
    if not daily_df.empty:
        normal_kwh = np.maximum(0.0, daily_df["Total_kWh"] - daily_df["Wasted_kWh"])
        fig_daily.add_trace(
            go.Bar(
                x=daily_df["date"],
                y=normal_kwh,
                name="NORMAL_KWH",
                marker_color="rgba(255, 255, 255, 0.85)",
            )
        )
        fig_daily.add_trace(
            go.Bar(
                x=daily_df["date"],
                y=daily_df["Wasted_kWh"],
                name="WASTED_KWH",
                marker_color="#6366f1",
            )
        )
        fig_daily.add_trace(
            go.Scatter(
                x=daily_df["date"],
                y=daily_df["Expected_kWh"],
                name="EXPECTED_DAILY_KWH",
                mode="lines",
                line=dict(color="rgba(255, 255, 255, 0.55)", width=1.4, dash="dot"),
            )
        )
    _apply_arch_style(fig_daily, "DAILY_CONSUMPTION_VS_WASTE", height=360)
    fig_daily.update_layout(barmode="stack", xaxis_title="DATE", yaxis_title="ENERGY (KWH)")

    fig_weekly = go.Figure()
    if not weekly_df.empty:
        fig_weekly.add_trace(
            go.Bar(
                x=weekly_df["Week"],
                y=weekly_df["Total_kWh"],
                name="TOTAL_KWH",
                marker_color="rgba(255, 255, 255, 0.85)",
            )
        )
        fig_weekly.add_trace(
            go.Bar(
                x=weekly_df["Week"],
                y=weekly_df["Wasted_kWh"],
                name="WASTED_KWH",
                marker_color="#6366f1",
            )
        )
    _apply_arch_style(fig_weekly, "WEEKLY_CONSUMPTION_VS_WASTE", height=360)
    fig_weekly.update_layout(barmode="group", xaxis_title="WEEK_START", yaxis_title="ENERGY (KWH)")
    return fig_daily, fig_weekly


def plot_night_ewma_cusum(df: pd.DataFrame) -> go.Figure:
    """Visualize EWMA and CUSUM control charts for night-time base-load drift."""
    night_df = df[df["is_night"] == 1].copy()
    if night_df.empty:
        fig = go.Figure()
        return _apply_arch_style(fig, "NO_NIGHT_READINGS_IN_RANGE", height=360)

    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.12,
        subplot_titles=(
            "EWMA_NIGHT_BASE_LOAD_MONITOR (KW)",
            "UPPER_CUSUM_DRIFT_STATISTIC (KW)",
        ),
    )

    ucl = float(night_df["night_ewma_ucl"].iloc[0])
    mu_0 = float(night_df["night_baseline_mu"].iloc[0])
    h_val = float(night_df["night_cusum_h"].iloc[0])

    fig.add_trace(
        go.Scatter(
            x=night_df["timestamp"],
            y=night_df["ewma_night_z"],
            name="EWMA_Z",
            line=dict(color="#FFFFFF", width=1.8),
        ),
        row=1,
        col=1,
    )
    fig.add_hline(
        y=ucl,
        line_dash="dash",
        line_color="#6366f1",
        annotation_text=f"EWMA_UCL ({ucl:.3f} kW)",
        row=1,
        col=1,
    )
    fig.add_hline(
        y=mu_0,
        line_dash="dot",
        line_color="rgba(255,255,255,0.4)",
        annotation_text=f"BASE_MU0 ({mu_0:.3f} kW)",
        row=1,
        col=1,
    )

    fig.add_trace(
        go.Scatter(
            x=night_df["timestamp"],
            y=night_df["cusum_night_s"],
            name="CUSUM_S+",
            line=dict(color="#6366f1", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(99, 102, 241, 0.16)",
        ),
        row=2,
        col=1,
    )
    fig.add_hline(
        y=h_val,
        line_dash="dash",
        line_color="#FFFFFF",
        annotation_text=f"CUSUM_H ({h_val:.3f} kW)",
        row=2,
        col=1,
    )

    _apply_arch_style(fig, "NIGHT_BASELOAD_DRIFT_CONTROL", height=440)
    return fig


def plot_waste_category_comparison(
    cat_df: pd.DataFrame,
) -> tuple[go.Figure, go.Figure]:
    """Create category comparison bar chart (kWh & ₹) and share donut chart."""
    if cat_df.empty:
        empty = go.Figure()
        _apply_arch_style(empty, "NO_WASTE_EVENTS_IN_FILTER", height=360)
        return empty, empty

    colors = [CATEGORY_COLORS.get(c, "#6366f1") for c in cat_df["Category"]]

    fig_bar = make_subplots(specs=[[{"secondary_y": True}]])
    fig_bar.add_trace(
        go.Bar(
            x=cat_df["Category"],
            y=cat_df["Wasted Energy (kWh)"],
            name="WASTED_KWH",
            marker_color=colors,
            text=cat_df["Wasted Energy (kWh)"].round(1),
            textposition="outside",
        ),
        secondary_y=False,
    )
    fig_bar.add_trace(
        go.Scatter(
            x=cat_df["Category"],
            y=cat_df["Estimated Cost (₹)"],
            name="COST_INR",
            mode="lines+markers",
            marker=dict(color="#6366f1", size=9, symbol="square"),
            line=dict(color="#6366f1", width=2),
        ),
        secondary_y=True,
    )
    _apply_arch_style(fig_bar, "WASTE_CATEGORY_KWH_VS_INR", height=380)
    fig_bar.update_yaxes(title_text="WASTED (KWH)", secondary_y=False)
    fig_bar.update_yaxes(title_text="COST (INR ₹)", secondary_y=True)

    fig_donut = px.pie(
        cat_df,
        names="Category",
        values="Estimated Cost (₹)",
        hole=0.58,
        color="Category",
        color_discrete_map=CATEGORY_COLORS,
    )
    fig_donut.update_traces(
        textposition="inside",
        textinfo="percent",
        marker=dict(line=dict(color="#000000", width=2)),
    )
    _apply_arch_style(fig_donut, "FINANCIAL_WASTE_SHARE", height=380)
    fig_donut.update_layout(showlegend=True)
    return fig_bar, fig_donut


def plot_model_comparison(comparison_df: pd.DataFrame) -> go.Figure:
    """Bar chart comparing Precision, Recall, and F1-Score across detectors."""
    if comparison_df.empty:
        fig = go.Figure()
        return _apply_arch_style(fig, "GROUND_TRUTH_REQUIRED", height=360)

    melted = comparison_df.melt(
        id_vars="Model",
        value_vars=["Precision", "Recall", "F1-Score"],
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        text_auto=".3f",
        color_discrete_map={
            "Precision": "rgba(255, 255, 255, 0.45)",
            "Recall": "#FFFFFF",
            "F1-Score": "#6366f1",
        },
    )
    _apply_arch_style(fig, "MODEL_PERFORMANCE_COMPARISON", height=380)
    fig.update_layout(yaxis=dict(range=[0, 1.12]))
    return fig


def plot_confusion_matrix_matplotlib(
    cm: np.ndarray, labels: List[str]
) -> plt.Figure:
    """Render a monochrome + indigo Matplotlib confusion matrix figure."""
    short_labels = [
        lbl.replace(" (Unoccupied)", "\n(Unocc.)")
        .replace("Standby / Phantom Load", "Standby /\nPhantom")
        .replace("Water Pump Left Running", "Water Pump\nRunning")
        .replace("Refrigerator Fault", "Fridge\nFault")
        for lbl in labels
    ]

    fig, ax = plt.subplots(figsize=(7.5, 5.4), dpi=140)
    fig.patch.set_facecolor("#000000")
    ax.set_facecolor("#000000")

    im = ax.imshow(cm, interpolation="nearest", cmap="Greys_r")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.yaxis.set_tick_params(color="#FFFFFF")
    plt.setp(plt.getp(cbar.ax.axes, "yticklabels"), color="#FFFFFF")

    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=short_labels,
        yticklabels=short_labels,
    )
    ax.set_ylabel("TRUE_LABEL", color="#FFFFFF", fontsize=9, fontweight="bold")
    ax.set_xlabel("PREDICTED_LABEL", color="#FFFFFF", fontsize=9, fontweight="bold")
    ax.set_title("RANDOM_FOREST_CONFUSION_MATRIX", color="#FFFFFF", fontsize=11, fontweight="bold", pad=12)

    ax.tick_params(colors="#FFFFFF")
    for spine in ax.spines.values():
        spine.set_edgecolor((1, 1, 1, 0.25))
        spine.set_linewidth(0.6)

    plt.setp(ax.get_xticklabels(), rotation=25, ha="right", rotation_mode="anchor", fontsize=8.5, color="#FFFFFF")
    plt.setp(ax.get_yticklabels(), fontsize=8.5, color="#FFFFFF")

    thresh = cm.max() / 2.0 if cm.size > 0 else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j,
                i,
                format(cm[i, j], "d"),
                ha="center",
                va="center",
                fontsize=9,
                fontweight="bold",
                color="#000000" if cm[i, j] > thresh else "#FFFFFF",
            )

    fig.tight_layout()
    return fig


def plot_feature_importance(feat_imp: pd.DataFrame, top_n: int = 12) -> go.Figure:
    """Horizontal bar chart of top Random Forest feature importances."""
    top_df = feat_imp.head(top_n).sort_values("importance", ascending=True)
    fig = px.bar(
        top_df,
        x="importance",
        y="feature",
        orientation="h",
        text_auto=".3f",
    )
    fig.update_traces(marker_color="#6366f1")
    _apply_arch_style(fig, f"TOP_{len(top_df)}_RF_FEATURE_IMPORTANCES", height=400)
    fig.update_layout(xaxis_title="IMPORTANCE_SCORE", yaxis_title="FEATURE")
    return fig


def plot_kmeans_patterns(
    cluster_profiles: pd.DataFrame,
    cluster_descriptions: Dict[int, str],
    daily_clusters: pd.DataFrame,
) -> tuple[go.Figure, go.Figure]:
    """Visualize K-means (k=4) 24-hour centroid load curves and day distribution."""
    fig_curves = go.Figure()
    palette = ["#FFFFFF", "#6366f1", "rgba(255,255,255,0.55)", "#A5B4FC"]
    hours = list(cluster_profiles.columns)

    for idx, cid in enumerate(cluster_profiles.index):
        label = cluster_descriptions.get(int(cid), f"Cluster {cid}").upper().replace(" ", "_")
        fig_curves.add_trace(
            go.Scatter(
                x=hours,
                y=cluster_profiles.loc[cid].values,
                name=f"C{cid}: {label}",
                mode="lines+markers",
                line=dict(color=palette[idx % len(palette)], width=2.2),
                marker=dict(size=5, symbol="square"),
            )
        )

    _apply_arch_style(fig_curves, "KMEANS_K4_DAILY_LOAD_PROFILES", height=390)
    fig_curves.update_layout(
        xaxis=dict(title="HOUR_OF_DAY (0-23)", dtick=2),
        yaxis_title="AVG_LOAD (KW)",
    )

    counts = (
        daily_clusters.groupby("pattern_name", as_index=False)
        .agg(Days=("date_str", "count"), Avg_kWh=("total_kwh", "mean"))
        .sort_values("Days", ascending=False)
    )
    counts["Avg_kWh"] = counts["Avg_kWh"].round(1)
    fig_dist = px.bar(
        counts,
        x="pattern_name",
        y="Days",
        text="Avg_kWh",
        color="pattern_name",
        color_discrete_sequence=palette,
    )
    fig_dist.update_traces(texttemplate="%{text} kWh/d", textposition="outside")
    _apply_arch_style(fig_dist, "DAYS_BY_KMEANS_CLUSTER", height=390)
    fig_dist.update_layout(
        showlegend=False,
        xaxis_title="PATTERN_ARCHETYPE",
        yaxis_title="DAYS",
    )
    return fig_curves, fig_dist
