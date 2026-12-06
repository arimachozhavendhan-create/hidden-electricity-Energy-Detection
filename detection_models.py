"""
AI and Machine Learning Waste Detection Models
--------------------------------------------
Implements:
1. Rule-based detector using excess consumption over expected load & EWMA/CUSUM
2. Unsupervised Isolation Forest anomaly detector
3. Supervised Random Forest multi-class waste classifier
4. K-means (k=4) daily electricity-use pattern clustering
5. Event-level grouping with severity scoring and human-readable explanations
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import StandardScaler

from data_generator import (
    ALL_LABELS,
    LABEL_AC_UNOCCUPIED,
    LABEL_FRIDGE_FAULT,
    LABEL_LIGHTS_UNOCCUPIED,
    LABEL_NORMAL,
    LABEL_STANDBY,
    LABEL_WATER_PUMP,
    generate_simulated_dataset,
)
from feature_engineering import (
    MODEL_FEATURE_COLUMNS,
    ExpectedLoadProfiler,
    engineer_features,
)
from preprocessing import chronological_split


@dataclass
class DetectionPipelineResult:
    df: pd.DataFrame
    train_len: int
    split_info: Dict[str, Any]
    has_ground_truth: bool
    used_transfer_rf: bool
    rf_metrics: Dict[str, Any]
    model_comparison: pd.DataFrame
    confusion_mat: Optional[np.ndarray]
    confusion_labels: List[str]
    classification_rep: Optional[pd.DataFrame]
    feature_importance: pd.DataFrame
    daily_clusters: pd.DataFrame
    cluster_profiles: pd.DataFrame
    cluster_descriptions: Dict[int, str]


def apply_rule_based_detection(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
    """
    Deterministic, explainable rule-based detector using excess load over
    expected load, occupancy, temperature, duration, and EWMA/CUSUM night drift.
    """
    labels: List[str] = []
    confs: List[float] = []
    reasons: List[str] = []

    for row in df.itertuples(index=False):
        excess = float(row.excess_load_kw)
        occ = int(row.occupancy)
        hour = int(row.hour)
        temp = float(row.outdoor_temp_c)
        consec = int(row.consecutive_excess_steps)
        roll_1h = float(row.rolling_excess_1h)
        roll_3h = float(row.rolling_excess_3h)
        is_night = int(row.is_night)
        night_drift = int(row.night_drift_flag)

        if occ == 0 and excess >= 0.90 and temp >= 26.0 and (consec >= 2 or roll_1h >= 0.65):
            labels.append(LABEL_AC_UNOCCUPIED)
            confs.append(min(0.97, 0.72 + (excess - 0.90) * 0.25))
            reasons.append(
                f"High excess load (+{excess:.2f} kW) while unoccupied at {temp:.1f}°C."
            )
        elif 0.55 <= excess < 1.15 and consec >= 3 and 6 <= hour <= 21:
            labels.append(LABEL_WATER_PUMP)
            confs.append(min(0.94, 0.68 + min(consec, 8) * 0.03))
            reasons.append(
                f"Sustained motor-like surge (+{excess:.2f} kW) for {consec * 15} min exceeding normal tank-fill window."
            )
        elif 0.25 <= excess < 0.58 and (roll_3h >= 0.20 or consec >= 6):
            labels.append(LABEL_FRIDGE_FAULT)
            confs.append(min(0.92, 0.65 + min(roll_3h, 0.45) * 0.50))
            reasons.append(
                f"Prolonged mid-level compressor excess (+{excess:.2f} kW, 3h avg +{roll_3h:.2f} kW)."
            )
        elif occ == 0 and 0.12 <= excess < 0.45 and 9 <= hour <= 22:
            labels.append(LABEL_LIGHTS_UNOCCUPIED)
            confs.append(min(0.89, 0.62 + (excess - 0.12) * 0.7))
            reasons.append(
                f"Unoccupied lighting/appliance excess (+{excess:.2f} kW) during day/evening absence."
            )
        elif (is_night == 1 and (night_drift == 1 or excess >= 0.11)) or (
            occ == 0 and 0.09 <= excess < 0.24 and roll_1h >= 0.08
        ):
            labels.append(LABEL_STANDBY)
            confs.append(min(0.90, 0.62 + (0.12 if night_drift else 0.0) + excess * 0.4))
            drift_note = " confirmed by night EWMA/CUSUM drift" if night_drift else ""
            reasons.append(
                f"Elevated night/unoccupied phantom base load (+{excess:.2f} kW){drift_note}."
            )
        else:
            labels.append(LABEL_NORMAL)
            confs.append(0.90 if excess < 0.08 else 0.65)
            reasons.append("Consumption within expected household load profile.")

    return (
        pd.Series(labels, index=df.index),
        pd.Series(np.round(confs, 3), index=df.index),
        pd.Series(reasons, index=df.index),
    )


def _train_reference_rf() -> Tuple[RandomForestClassifier, ExpectedLoadProfiler]:
    """Fallback pre-trained Random Forest on simulated data for unlabeled uploads."""
    sim_df = generate_simulated_dataset(days=90, seed=42)
    sim_df["interval_hours"] = 0.25
    train_df, _, _ = chronological_split(sim_df, train_days=60)
    profiler = ExpectedLoadProfiler().fit(train_df)
    feat_df = engineer_features(sim_df, profiler, train_len=len(train_df))
    train_feat = feat_df.iloc[: len(train_df)]
    rf = RandomForestClassifier(
        n_estimators=180,
        max_depth=16,
        min_samples_leaf=2,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(train_feat[MODEL_FEATURE_COLUMNS], train_feat["waste_label"])
    return rf, profiler


def _compute_binary_metrics(
    y_true_bin: np.ndarray, y_pred_bin: np.ndarray, name: str
) -> Dict[str, Any]:
    return {
        "Model": name,
        "Precision": round(float(precision_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
        "F1-Score": round(float(f1_score(y_true_bin, y_pred_bin, zero_division=0)), 4),
    }


def _fit_kmeans_daily_patterns(
    df: pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[int, str]]:
    """
    Cluster daily 24-hour electricity load shapes into k=4 household usage patterns.
    """
    work = df.copy()
    work["date_str"] = work["timestamp"].dt.strftime("%Y-%m-%d")
    hourly = (
        work.groupby(["date_str", "hour"])["load_kw"]
        .mean()
        .unstack(fill_value=np.nan)
    )
    # Ensure all 24 hours 0..23 exist
    for h in range(24):
        if h not in hourly.columns:
            hourly[h] = np.nan
    hourly = hourly[sorted(hourly.columns)]
    hourly = hourly.ffill(axis=1).bfill(axis=1).fillna(float(work["load_kw"].mean()))

    daily_stats = work.groupby("date_str").agg(
        total_kwh=("load_kw", lambda s: float((s * work.loc[s.index, "interval_hours"]).sum())),
        mean_kw=("load_kw", "mean"),
        peak_kw=("load_kw", "max"),
        night_kw=("load_kw", lambda s: float(s[work.loc[s.index, "is_night"] == 1].mean()) if (work.loc[s.index, "is_night"] == 1).any() else float(s.min())),
        occupancy_rate=("occupancy", "mean"),
        is_weekend=("is_weekend", "max"),
    )

    n_days = len(hourly)
    n_clusters = min(4, max(1, n_days))
    scaler = StandardScaler()
    X_cluster = scaler.fit_transform(hourly.to_numpy())

    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    cluster_ids = kmeans.fit_predict(X_cluster)

    daily_stats = daily_stats.loc[hourly.index].copy()
    daily_stats["cluster_id"] = cluster_ids
    daily_stats["date"] = pd.to_datetime(daily_stats.index)

    # Compute hourly centroid profile per cluster
    hourly_with_cluster = hourly.copy()
    hourly_with_cluster["cluster_id"] = cluster_ids
    cluster_profiles = hourly_with_cluster.groupby("cluster_id").mean()

    # Automatically assign meaningful names based on centroid characteristics
    summary = daily_stats.groupby("cluster_id").agg(
        avg_kwh=("total_kwh", "mean"),
        avg_night=("night_kw", "mean"),
        avg_peak=("peak_kw", "mean"),
    )
    daytime_cols = [h for h in range(10, 17)]
    evening_cols = [h for h in range(18, 23)]
    summary["day_load"] = cluster_profiles[daytime_cols].mean(axis=1)
    summary["eve_load"] = cluster_profiles[evening_cols].mean(axis=1)

    descriptions: Dict[int, str] = {}
    used_names = set()
    # Rank clusters cleanly so each gets a distinct human-readable archetype
    sorted_by_kwh = summary.sort_values("avg_kwh").index.tolist()
    for rank, cid in enumerate(sorted_by_kwh):
        row = summary.loc[cid]
        if rank == 0 and "Low-Usage / Away Day" not in used_names:
            name = "Low-Usage / Away Day"
        elif row["avg_night"] == summary["avg_night"].max() and "High Base-Load / Waste-Prone Day" not in used_names:
            name = "High Base-Load / Waste-Prone Day"
        elif row["day_load"] >= row["eve_load"] and "High Daytime Cooling Day" not in used_names:
            name = "High Daytime Cooling Day"
        elif "Evening Peak Family Day" not in used_names:
            name = "Evening Peak Family Day"
        else:
            fallback_pool = [
                "Balanced Routine Day",
                "High Daytime Cooling Day",
                "High Base-Load / Waste-Prone Day",
                "Evening Peak Family Day",
            ]
            name = next((n for n in fallback_pool if n not in used_names), f"Pattern {cid}")
        used_names.add(name)
        descriptions[int(cid)] = name

    daily_stats["pattern_name"] = daily_stats["cluster_id"].map(descriptions)
    return daily_stats.reset_index(), cluster_profiles, descriptions


def run_detection_pipeline(df_clean: pd.DataFrame, metadata: Dict[str, Any]) -> DetectionPipelineResult:
    """
    Execute chronological split, feature engineering, expected-load profiling,
    EWMA/CUSUM drift detection, Rule-based detection, Isolation Forest,
    Random Forest classification, and K-means (k=4) daily clustering.
    """
    train_df, test_df, split_info = chronological_split(df_clean, train_days=60)
    train_len = len(train_df)
    has_gt = bool(metadata.get("has_ground_truth", False)) and "waste_label" in df_clean.columns

    # 1. Expected-load profile & feature engineering
    profiler = ExpectedLoadProfiler().fit(train_df)
    feat_df = engineer_features(df_clean, profiler=profiler, train_len=train_len)

    # 2. Rule-based detector
    rule_pred, rule_conf, rule_reason = apply_rule_based_detection(feat_df)
    feat_df["rule_pred"] = rule_pred
    feat_df["rule_conf"] = rule_conf
    feat_df["rule_reason"] = rule_reason

    # 3. Isolation Forest (unsupervised anomaly detector fit on training window)
    iso_scaler = StandardScaler()
    X_train_iso = iso_scaler.fit_transform(feat_df.iloc[:train_len][MODEL_FEATURE_COLUMNS])
    X_all_iso = iso_scaler.transform(feat_df[MODEL_FEATURE_COLUMNS])

    iso_model = IsolationForest(
        n_estimators=150,
        contamination=0.14,
        random_state=42,
        n_jobs=-1,
    )
    iso_model.fit(X_train_iso)
    iso_raw = iso_model.predict(X_all_iso)  # -1 = anomaly, 1 = normal
    iso_scores = -iso_model.decision_function(X_all_iso)  # higher = more anomalous
    # Normalize anomaly score to [0.05, 0.99]
    s_min, s_max = float(iso_scores.min()), float(iso_scores.max())
    denom = max(s_max - s_min, 1e-6)
    iso_conf = np.clip((iso_scores - s_min) / denom, 0.05, 0.99)

    feat_df["iso_anomaly"] = (iso_raw == -1).astype(int)
    feat_df["iso_conf"] = np.round(iso_conf, 3)

    # 4. Random Forest classifier
    used_transfer_rf = False
    if has_gt and feat_df.iloc[:train_len]["waste_label"].nunique() >= 2:
        rf_model = RandomForestClassifier(
            n_estimators=220,
            max_depth=16,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1,
        )
        rf_model.fit(
            feat_df.iloc[:train_len][MODEL_FEATURE_COLUMNS],
            feat_df.iloc[:train_len]["waste_label"],
        )
    else:
        rf_model, _ = _train_reference_rf()
        used_transfer_rf = True

    rf_probs = rf_model.predict_proba(feat_df[MODEL_FEATURE_COLUMNS])
    rf_classes = list(rf_model.classes_)
    rf_pred_idx = np.argmax(rf_probs, axis=1)
    feat_df["rf_pred"] = [rf_classes[i] for i in rf_pred_idx]
    feat_df["rf_conf"] = np.round(np.max(rf_probs, axis=1), 3)

    # Hybrid AI label: combines RF prediction with rule-based confirmation when RF says Normal
    # but strong physical rule/night drift triggers, or assigns RF class directly.
    hybrid_pred = feat_df["rf_pred"].copy()
    hybrid_conf = feat_df["rf_conf"].copy()
    rf_normal_mask = (feat_df["rf_pred"] == LABEL_NORMAL) & (
        (feat_df["rule_pred"] != LABEL_NORMAL)
        & (feat_df["iso_anomaly"] == 1)
        & (feat_df["excess_load_kw"] >= 0.16)
    )
    hybrid_pred[rf_normal_mask] = feat_df.loc[rf_normal_mask, "rule_pred"]
    hybrid_conf[rf_normal_mask] = np.round(
        0.5 * feat_df.loc[rf_normal_mask, "rule_conf"]
        + 0.5 * feat_df.loc[rf_normal_mask, "iso_conf"],
        3,
    )
    feat_df["hybrid_pred"] = hybrid_pred
    feat_df["hybrid_conf"] = hybrid_conf

    # Feature importance DataFrame
    feat_imp = pd.DataFrame(
        {
            "feature": MODEL_FEATURE_COLUMNS,
            "importance": rf_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False).reset_index(drop=True)

    # 5. Evaluation metrics on chronological test split (when ground truth exists)
    rf_metrics: Dict[str, Any] = {}
    comparison_rows: List[Dict[str, Any]] = []
    cm: Optional[np.ndarray] = None
    cm_labels: List[str] = []
    class_rep_df: Optional[pd.DataFrame] = None

    if has_gt:
        test_slice = feat_df.iloc[train_len:].copy()
        y_true = test_slice["waste_label"].to_numpy()
        y_rf = test_slice["rf_pred"].to_numpy()
        y_rule = test_slice["rule_pred"].to_numpy()
        y_hybrid = test_slice["hybrid_pred"].to_numpy()

        y_true_bin = (y_true != LABEL_NORMAL).astype(int)
        y_rf_bin = (y_rf != LABEL_NORMAL).astype(int)
        y_rule_bin = (y_rule != LABEL_NORMAL).astype(int)
        y_iso_bin = test_slice["iso_anomaly"].to_numpy()
        y_hybrid_bin = (y_hybrid != LABEL_NORMAL).astype(int)

        rf_bin_p = float(precision_score(y_true_bin, y_rf_bin, zero_division=0))
        rf_bin_r = float(recall_score(y_true_bin, y_rf_bin, zero_division=0))
        rf_bin_f1 = float(f1_score(y_true_bin, y_rf_bin, zero_division=0))

        rf_weighted_p = float(precision_score(y_true, y_rf, average="weighted", zero_division=0))
        rf_weighted_r = float(recall_score(y_true, y_rf, average="weighted", zero_division=0))
        rf_weighted_f1 = float(f1_score(y_true, y_rf, average="weighted", zero_division=0))

        rf_metrics = {
            "binary_precision": round(rf_bin_p, 4),
            "binary_recall": round(rf_bin_r, 4),
            "binary_f1": round(rf_bin_f1, 4),
            "weighted_precision": round(rf_weighted_p, 4),
            "weighted_recall": round(rf_weighted_r, 4),
            "weighted_f1": round(rf_weighted_f1, 4),
            "test_samples": len(test_slice),
        }

        comparison_rows = [
            _compute_binary_metrics(y_true_bin, y_rule_bin, "Rule-Based Detector"),
            _compute_binary_metrics(y_true_bin, y_iso_bin, "Isolation Forest (Unsupervised)"),
            _compute_binary_metrics(y_true_bin, y_rf_bin, "Random Forest (Supervised)"),
            _compute_binary_metrics(y_true_bin, y_hybrid_bin, "Hybrid AI (RF + Rules + IF)"),
        ]

        present_labels = [lbl for lbl in ALL_LABELS if (lbl in y_true) or (lbl in y_rf)]
        cm_labels = present_labels
        cm = confusion_matrix(y_true, y_rf, labels=present_labels)

        rep_dict = classification_report(
            y_true, y_rf, labels=present_labels, output_dict=True, zero_division=0
        )
        rep_rows = []
        for lbl in present_labels:
            stats = rep_dict.get(lbl, {})
            rep_rows.append(
                {
                    "Category": lbl,
                    "Precision": round(float(stats.get("precision", 0.0)), 4),
                    "Recall": round(float(stats.get("recall", 0.0)), 4),
                    "F1-Score": round(float(stats.get("f1-score", 0.0)), 4),
                    "Support": int(stats.get("support", 0)),
                }
            )
        class_rep_df = pd.DataFrame(rep_rows)

    comparison_df = pd.DataFrame(comparison_rows)

    # 6. K-Means (k=4) Daily Pattern Clustering
    daily_clusters, cluster_profiles, cluster_descriptions = _fit_kmeans_daily_patterns(
        feat_df
    )
    day_pattern_map = dict(
        zip(daily_clusters["date_str"], daily_clusters["pattern_name"])
    )
    feat_df["daily_pattern"] = (
        feat_df["timestamp"].dt.strftime("%Y-%m-%d").map(day_pattern_map)
    )

    return DetectionPipelineResult(
        df=feat_df,
        train_len=train_len,
        split_info=split_info,
        has_ground_truth=has_gt,
        used_transfer_rf=used_transfer_rf,
        rf_metrics=rf_metrics,
        model_comparison=comparison_df,
        confusion_mat=cm,
        confusion_labels=cm_labels,
        classification_rep=class_rep_df,
        feature_importance=feat_imp,
        daily_clusters=daily_clusters,
        cluster_profiles=cluster_profiles,
        cluster_descriptions=cluster_descriptions,
    )


def build_event_explanation(
    category: str,
    avg_load: float,
    expected_load: float,
    peak_excess: float,
    duration_min: int,
    avg_temp: float,
    unoccupied_pct: float,
    night_drift: bool,
) -> str:
    """Create a clear, plain-English explanation of why a waste event was flagged."""
    excess_avg = max(0.0, avg_load - expected_load)
    if category == LABEL_AC_UNOCCUPIED:
        return (
            f"Household was unoccupied ({unoccupied_pct:.0f}% of event) while load averaged "
            f"{avg_load:.2f} kW vs expected {expected_load:.2f} kW (+{excess_avg:.2f} kW excess, "
            f"peak +{peak_excess:.2f} kW) at {avg_temp:.1f}°C for {duration_min} min — characteristic of AC left running."
        )
    if category == LABEL_STANDBY:
        drift_txt = " Night-time EWMA/CUSUM control limits were exceeded." if night_drift else ""
        return (
            f"Continuous phantom/standby draw averaged {avg_load:.2f} kW vs {expected_load:.2f} kW baseline "
            f"(+{excess_avg:.2f} kW) across {duration_min} min during low-activity/night hours.{drift_txt}"
        )
    if category == LABEL_FRIDGE_FAULT:
        return (
            f"Sustained mid-range compressor draw (+{excess_avg:.2f} kW above expected, peak +{peak_excess:.2f} kW) "
            f"persisted for {duration_min} min without normal off-cycles, indicating refrigerator compressor strain or seal issue."
        )
    if category == LABEL_WATER_PUMP:
        return (
            f"Motor surge averaging +{excess_avg:.2f} kW (peak +{peak_excess:.2f} kW) ran continuously for "
            f"{duration_min} min, well past a typical 15–30 min overhead tank refill."
        )
    if category == LABEL_LIGHTS_UNOCCUPIED:
        return (
            f"Lighting-scale load (+{excess_avg:.2f} kW over {expected_load:.2f} kW baseline) remained active for "
            f"{duration_min} min while occupancy was 0 ({unoccupied_pct:.0f}% away)."
        )
    return (
        f"Unusual load of {avg_load:.2f} kW vs expected {expected_load:.2f} kW "
        f"(+{excess_avg:.2f} kW) sustained for {duration_min} min."
    )


def extract_waste_events(
    df: pd.DataFrame,
    engine: str = "Hybrid AI (RF + Rules)",
    tariff_inr: float = 8.0,
) -> pd.DataFrame:
    """
    Group consecutive waste intervals of the same category into actionable events
    with kWh wasted, ₹ cost, confidence, severity, and explanation.
    """
    work = df.copy().sort_values("timestamp").reset_index(drop=True)

    if engine == "Random Forest":
        pred_col, conf_col = "rf_pred", "rf_conf"
    elif engine == "Rule-Based":
        pred_col, conf_col = "rule_pred", "rule_conf"
    elif engine == "Isolation Forest":
        # Map Isolation Forest binary anomalies to rule-based category or generic Anomaly
        work["iso_mapped_pred"] = np.where(
            work["iso_anomaly"] == 1,
            np.where(work["rule_pred"] != LABEL_NORMAL, work["rule_pred"], LABEL_STANDBY),
            LABEL_NORMAL,
        )
        pred_col, conf_col = "iso_mapped_pred", "iso_conf"
    else:
        pred_col, conf_col = "hybrid_pred", "hybrid_conf"

    work["active_pred"] = work[pred_col]
    work["active_conf"] = work[conf_col]

    # Group contiguous runs with identical active_pred
    run_id = (work["active_pred"] != work["active_pred"].shift(1)).cumsum()
    work["run_id"] = run_id

    waste_rows = work[work["active_pred"] != LABEL_NORMAL]
    if waste_rows.empty:
        return pd.DataFrame(
            columns=[
                "event_id",
                "category",
                "start_time",
                "end_time",
                "duration_minutes",
                "intervals",
                "avg_load_kw",
                "expected_avg_kw",
                "peak_excess_kw",
                "wasted_kwh",
                "estimated_cost_inr",
                "confidence_pct",
                "severity",
                "explanation",
            ]
        )

    events: List[Dict[str, Any]] = []
    for idx, (_, grp) in enumerate(waste_rows.groupby("run_id", sort=True), start=1):
        category = str(grp["active_pred"].iloc[0])
        intervals = len(grp)
        interval_hrs = grp["interval_hours"]
        duration_min = int(round(interval_hrs.sum() * 60.0))

        # Estimate wasted kWh: excess over expected load (minimum floor 0.05 kW * hours if flagged)
        excess_series = np.maximum(grp["excess_load_kw"], 0.05)
        wasted_kwh = float((excess_series * interval_hrs).sum())
        cost_inr = wasted_kwh * tariff_inr

        avg_load = float(grp["load_kw"].mean())
        expected_avg = float(grp["expected_load_kw"].mean())
        peak_excess = float(grp["excess_load_kw"].max())
        conf_pct = float(grp["active_conf"].mean() * 100.0)
        avg_temp = float(grp["outdoor_temp_c"].mean())
        unocc_pct = float((1 - grp["occupancy"]).mean() * 100.0)
        night_drift = bool(grp["night_drift_flag"].max() == 1)

        if wasted_kwh >= 1.5 or peak_excess >= 0.85 or (
            category == LABEL_AC_UNOCCUPIED and duration_min >= 60
        ):
            severity = "High"
        elif wasted_kwh >= 0.45 or duration_min >= 90:
            severity = "Medium"
        else:
            severity = "Low"

        explanation = build_event_explanation(
            category=category,
            avg_load=avg_load,
            expected_load=expected_avg,
            peak_excess=peak_excess,
            duration_min=duration_min,
            avg_temp=avg_temp,
            unoccupied_pct=unocc_pct,
            night_drift=night_drift,
        )

        events.append(
            {
                "event_id": f"EVT-{idx:03d}",
                "category": category,
                "start_time": grp["timestamp"].iloc[0],
                "end_time": grp["timestamp"].iloc[-1] + pd.Timedelta(minutes=15),
                "duration_minutes": duration_min,
                "intervals": intervals,
                "avg_load_kw": round(avg_load, 3),
                "expected_avg_kw": round(expected_avg, 3),
                "peak_excess_kw": round(peak_excess, 3),
                "wasted_kwh": round(wasted_kwh, 3),
                "estimated_cost_inr": round(cost_inr, 2),
                "confidence_pct": round(conf_pct, 1),
                "severity": severity,
                "explanation": explanation,
            }
        )

    events_df = pd.DataFrame(events).sort_values(
        "start_time", ascending=False
    ).reset_index(drop=True)
    return events_df
