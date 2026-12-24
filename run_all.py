"""
ML-10 End-to-End Pipeline Runner
Generates dataset, trains 3 models, evaluates time-ordered & machine-held-out splits,
simulates inspection scheduling, produces plots, error analysis, and HTML dashboard.
"""

from __future__ import annotations

from pathlib import Path
import json
import joblib
import numpy as np
import pandas as pd

from src.data_generator import SimulatorConfig, save_raw_dataset
from src.features import prepare_features_and_targets, get_feature_matrix, FEATURE_COLUMNS
from src.models import (
    UsageAgeBaseline,
    CalibratedGBTModel,
    DiscreteHazardModel,
    build_actionable_alerts,
)
from src.scheduler import simulate_inspection_schedule
from src.evaluate import evaluate_predictions, generate_visualizations, write_html_dashboard


ROOT = Path(__file__).resolve().parent
RAW_PATH = ROOT / "data" / "raw" / "sensor_logs.csv"
PROC_PATH = ROOT / "data" / "processed" / "features.csv"
ARTIFACTS_DIR = ROOT / "artifacts"


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    PROC_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Data acquisition (synthetic simulator with disclosed rules)
    cfg = SimulatorConfig(seed=42, n_days=120, missing_rate=0.04, horizon_hours=24.0)
    raw_df = save_raw_dataset(RAW_PATH, cfg)

    # 2. Leakage-free, maintenance-reset-aware features
    feat_df = prepare_features_and_targets(raw_df, horizon_hours=cfg.horizon_hours, exclude_post_fault=True)
    feat_df.to_csv(PROC_PATH, index=False)

    # 3. Splits: Time-Ordered (M-01..M-06) + Machine-Held-Out (M-07) + New Machine (M-08)
    fleet_hist = feat_df[feat_df["machine_id"].isin(["M-01", "M-02", "M-03", "M-04", "M-05", "M-06"])].copy()
    cutoff_ts = fleet_hist["timestamp"].quantile(0.70)
    train_df = fleet_hist[fleet_hist["timestamp"] <= cutoff_ts].copy()
    time_test_df = fleet_hist[fleet_hist["timestamp"] > cutoff_ts].copy()
    holdout_df = feat_df[feat_df["machine_id"] == "M-07"].copy()
    new_machine_df = feat_df[feat_df["machine_id"] == "M-08"].copy()

    X_train, y_train = get_feature_matrix(train_df)
    X_time, _ = get_feature_matrix(time_test_df)
    X_hold, _ = get_feature_matrix(holdout_df)

    # 4. Train 3 models (FR-02)
    baseline = UsageAgeBaseline().fit(X_train, y_train)
    gbt = CalibratedGBTModel().fit(X_train, y_train)
    hazard = DiscreteHazardModel().fit(X_train, y_train)

    models = [baseline, gbt, hazard]
    eval_rows = []
    for m in models:
        eval_rows.append(evaluate_predictions(time_test_df, m.predict_proba(X_time), m.name, "Time-Ordered (M-01..M-06)"))
        eval_rows.append(evaluate_predictions(holdout_df, m.predict_proba(X_hold), m.name, "Machine-Held-Out (M-07)"))

    results_df = pd.DataFrame(eval_rows)
    results_df.to_csv(ARTIFACTS_DIR / "results_table.csv", index=False)

    # 5. Technician capacity trade-off on Holdout + Time-Test combined (FR-04, AT-03)
    eval_combined = pd.concat([time_test_df, holdout_df], ignore_index=True)
    X_comb, _ = get_feature_matrix(eval_combined)
    eval_combined["risk_score"] = gbt.predict_proba(X_comb)

    tradeoff_rows = []
    for budget in [2.0, 4.0, 6.0, 8.0]:
        sched = simulate_inspection_schedule(eval_combined, daily_budget_hours=budget, inspection_duration_hours=2.0)
        tradeoff_rows.append({
            "daily_budget_hours": budget,
            "total_inspections": sched.total_inspections_scheduled,
            "total_fault_events": sched.total_fault_events,
            "events_caught": sched.events_caught,
            "events_missed": sched.events_missed,
            "unnecessary_inspections": sched.unnecessary_inspections,
            "total_cost_usd": sched.total_cost,
        })
    pd.DataFrame(tradeoff_rows).to_csv(ARTIFACTS_DIR / "schedule_tradeoff.csv", index=False)

    # 6. Error analysis (3 concrete examples)
    eval_combined["pred"] = (eval_combined["risk_score"] >= 0.45).astype(int)
    fps = eval_combined[(eval_combined["target_at_risk"] == 0) & (eval_combined["pred"] == 1)].head(2)
    fns = eval_combined[(eval_combined["target_at_risk"] == 1) & (eval_combined["pred"] == 0)].head(1)
    err_df = pd.concat([fps, fns], ignore_index=True)[
        ["machine_id", "timestamp", "hours_since_maintenance", "vib_clean", "temp_clean", "target_at_risk", "risk_score", "pred"]
    ]
    err_df.to_csv(ARTIFACTS_DIR / "error_analysis.csv", index=False)

    # 7. Actionable alerts including New Machine M-08 applicability check (FR-05, AT-02)
    known_with_history = set(train_df[train_df["censoring_flag"] == 0]["machine_id"].unique())
    alert_pool = pd.concat([holdout_df.tail(150), new_machine_df.tail(30)], ignore_index=True)
    X_pool, _ = get_feature_matrix(alert_pool)
    pool_probs = gbt.predict_proba(X_pool)
    alerts = build_actionable_alerts(
        alert_pool,
        pool_probs,
        known_machines_with_history=known_with_history,
        train_means=gbt.feature_means_,
        train_stds=gbt.feature_stds_,
        horizon_hours=cfg.horizon_hours,
        threshold=0.30,
    )

    # 8. Save model bundle, visualizations & HTML dashboard
    bundle = {
        "version": "1.0.0",
        "horizon_hours": cfg.horizon_hours,
        "feature_columns": FEATURE_COLUMNS,
        "gbt_model": gbt,
        "baseline_model": baseline,
        "hazard_model": hazard,
        "known_machines_with_history": known_with_history,
        "train_means": gbt.feature_means_,
        "train_stds": gbt.feature_stds_,
    }
    joblib.dump(bundle, ARTIFACTS_DIR / "model_bundle.joblib")

    generate_visualizations(raw_df, feat_df, results_df, tradeoff_rows, ARTIFACTS_DIR)
    write_html_dashboard(alerts, results_df, tradeoff_rows, ARTIFACTS_DIR / "dashboard.html")

    # Summary JSON for quick inspection
    eda_summary = {
        "raw_rows": int(len(raw_df)),
        "pre_fault_rows": int(len(feat_df)),
        "post_fault_excluded": int(len(raw_df) - len(feat_df)),
        "at_risk_rate": round(float(feat_df["target_at_risk"].mean()), 4),
        "temp_missing_rate": round(float(raw_df["temperature"].isna().mean()), 4),
        "vib_missing_rate": round(float(raw_df["vibration"].isna().mean()), 4),
    }
    (ARTIFACTS_DIR / "eda_summary.json").write_text(json.dumps(eda_summary, indent=2), encoding="utf-8")

    print("=== ML-10 Pipeline Complete ===")
    print("EDA Summary:", eda_summary)
    print("\nModel Comparison:")
    print(results_df.to_string(index=False))
    print("\nTechnician Capacity Trade-Off:")
    print(pd.DataFrame(tradeoff_rows).to_string(index=False))


if __name__ == "__main__":
    main()
