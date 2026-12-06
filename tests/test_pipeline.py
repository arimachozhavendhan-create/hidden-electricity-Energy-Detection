"""End-to-end verification tests for Energy Detective modules."""

from __future__ import annotations

import io
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_generator import WASTE_CATEGORIES, save_sample_dataset
from detection_models import extract_waste_events, run_detection_pipeline
from energy_calculator import (
    calculate_kpis,
    compute_daily_and_weekly_usage,
    summarize_by_category,
)
from preprocessing import load_and_validate_csv
from recommendations import generate_recommendations
from visualizations import (
    plot_confusion_matrix_matplotlib,
    plot_daily_and_weekly_usage,
    plot_feature_importance,
    plot_kmeans_patterns,
    plot_load_monitoring,
    plot_model_comparison,
    plot_night_ewma_cusum,
    plot_waste_category_comparison,
)


def main() -> None:
    sample_path = ROOT / "data" / "sample_energy_data.csv"
    save_sample_dataset(sample_path)

    # 1. Validate sample dataset (8,640 rows, 90 days)
    val = load_and_validate_csv(sample_path, is_simulated=True, source_name="Sample")
    assert val.is_valid and val.df is not None, f"Validation failed: {val.errors}"
    assert len(val.df) == 8640, f"Expected 8640 rows, got {len(val.df)}"
    assert val.metadata["total_days"] == 90

    # 2. Run full AI/ML detection pipeline
    res = run_detection_pipeline(val.df, val.metadata)
    assert res.train_len == 5760, f"Expected 5760 train rows, got {res.train_len}"
    assert res.has_ground_truth
    assert not res.used_transfer_rf
    assert res.confusion_mat is not None
    assert len(res.cluster_descriptions) == 4

    print("RF Metrics (Test Split):", res.rf_metrics)
    print("\nModel Comparison:\n", res.model_comparison.to_string(index=False))
    print("\nPer-class Report:\n", res.classification_rep.to_string(index=False))

    # 3. Verify KPIs, Events, Category Summary, Recommendations across engines
    for engine in [
        "Hybrid AI (RF + Rules)",
        "Random Forest",
        "Rule-Based",
        "Isolation Forest",
    ]:
        events_df = extract_waste_events(res.df, engine=engine, tariff_inr=8.0)
        assert not events_df.empty, f"No events extracted for {engine}"
        kpis = calculate_kpis(res.df, events_df, tariff_inr=8.0)
        assert kpis["total_kwh"] > 0
        assert kpis["wasted_kwh"] > 0
        print(
            f"\n[{engine}] Total: {kpis['total_kwh']} kWh | Waste: {kpis['wasted_kwh']} kWh "
            f"| Cost: ₹{kpis['wasted_cost_inr']} | Events: {kpis['event_count']} | Saving: {kpis['saving_pct']}%"
        )

    hybrid_events = extract_waste_events(res.df, engine="Hybrid AI (RF + Rules)", tariff_inr=8.0)
    kpis_full = calculate_kpis(res.df, hybrid_events, tariff_inr=8.0)
    cat_df = summarize_by_category(hybrid_events, active_days=kpis_full["active_days"], tariff_inr=8.0)
    assert not cat_df.empty
    daily_df, weekly_df = compute_daily_and_weekly_usage(res.df, selected_categories=WASTE_CATEGORIES)
    assert not daily_df.empty and not weekly_df.empty
    recs = generate_recommendations(hybrid_events, active_days=kpis_full["active_days"], tariff_inr=8.0)
    assert len(recs) == 5

    # 4. Verify all visualizations build cleanly
    _ = plot_load_monitoring(res.df, selected_categories=WASTE_CATEGORIES)
    _ = plot_daily_and_weekly_usage(daily_df, weekly_df)
    _ = plot_night_ewma_cusum(res.df)
    _ = plot_waste_category_comparison(cat_df)
    _ = plot_model_comparison(res.model_comparison)
    fig_cm = plot_confusion_matrix_matplotlib(res.confusion_mat, res.confusion_labels)
    plt.close(fig_cm)
    _ = plot_feature_importance(res.feature_importance)
    _ = plot_kmeans_patterns(res.cluster_profiles, res.cluster_descriptions, res.daily_clusters)

    # 5. Verify custom unlabeled CSV upload & invalid CSV validation
    minimal_csv = val.df[["timestamp", "load_kw"]].head(200).to_csv(index=False)
    val_min = load_and_validate_csv(io.StringIO(minimal_csv), is_simulated=False, source_name="Minimal")
    assert val_min.is_valid and val_min.df is not None
    res_min = run_detection_pipeline(val_min.df, val_min.metadata)
    assert res_min.used_transfer_rf
    assert not res_min.has_ground_truth

    bad_csv = "col_a,col_b\n1,2\n3,4\n"
    val_bad = load_and_validate_csv(io.StringIO(bad_csv), is_simulated=False, source_name="Bad")
    assert not val_bad.is_valid and len(val_bad.errors) > 0

    print("\nALL PIPELINE & VISUALIZATION TESTS PASSED SUCCESSFULLY.")


if __name__ == "__main__":
    main()
