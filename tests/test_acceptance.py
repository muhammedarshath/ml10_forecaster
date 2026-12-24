"""
ML-10 Acceptance & Safety Tests (SRS Section 07 & Section 10).

Covers:
- NFR-01: Post-fault measurements excluded from pre-fault features.
- AT-01: Maintenance resets vibration readings -> features respect reset boundary.
- AT-02: New machine with no failure history -> applicability limits stated.
- AT-03: Reduced technician capacity -> recalculated policy & missed-event trade-offs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_generator import SimulatorConfig, simulate_workshop_fleet
from src.features import prepare_features_and_targets, get_feature_matrix
from src.models import CalibratedGBTModel, assess_applicability
from src.scheduler import simulate_inspection_schedule


def test_nfr01_excludes_post_fault_rows():
    raw = simulate_workshop_fleet(SimulatorConfig(seed=42, n_days=45))
    feat = prepare_features_and_targets(raw, horizon_hours=24.0, exclude_post_fault=True)
    assert not feat["is_post_fault"].any(), "Post-fault rows leaked into modeling dataset!"


def test_at01_maintenance_reset_boundary():
    # Construct synthetic trace with high vibration before maintenance, then reset
    df = pd.DataFrame([
        {
            "machine_id": "M-TEST", "timestamp": f"2026-01-01 {8+i:02d}:00:00",
            "operating_hours": float(100 + i),
            "temperature": 72.0 if i < 6 else 48.0,
            "vibration": 5.5 if i < 6 else 1.5,
            "load": 0.6,
            "maintenance_event": 1 if i == 6 else 0,
            "fault_date": "",
            "censoring_flag": 1,
        }
        for i in range(10)
    ])
    feat = prepare_features_and_targets(df, horizon_hours=24.0)
    post_reset = feat.iloc[6]
    assert post_reset["hours_since_maintenance"] == 0.0
    # Rolling mean at reset boundary must equal post-reset vibration (1.5), NOT pre-reset (5.5)
    assert abs(post_reset["vib_roll_mean_6h"] - 1.5) < 1e-6


def test_at02_new_machine_applicability_limit():
    raw = simulate_workshop_fleet(SimulatorConfig(seed=42, n_days=60))
    feat = prepare_features_and_targets(raw, horizon_hours=24.0)
    train_df = feat[feat["machine_id"].isin(["M-01", "M-02", "M-03", "M-04", "M-05", "M-06"])]
    new_machine_df = feat[feat["machine_id"] == "M-08"]
    assert len(new_machine_df) > 0

    X_train, y_train = get_feature_matrix(train_df)
    model = CalibratedGBTModel().fit(X_train, y_train)
    known = set(train_df[train_df["censoring_flag"] == 0]["machine_id"].unique())

    sample_row = new_machine_df.iloc[-1].copy()
    sample_row["risk_score"] = 0.85
    status = assess_applicability(sample_row, known, model.feature_means_, model.feature_stds_)
    assert "LIMITED_APPLICABILITY" in status["applicability_status"]
    assert "LOW_EPISTEMIC_CONFIDENCE" in status["confidence_label"]


def test_at03_reduced_technician_capacity_tradeoff():
    raw = simulate_workshop_fleet(SimulatorConfig(seed=42, n_days=90))
    feat = prepare_features_and_targets(raw, horizon_hours=24.0)
    train_df = feat[feat["machine_id"].isin(["M-01", "M-02", "M-03", "M-04"])]
    test_df = feat[feat["machine_id"].isin(["M-05", "M-06", "M-07"])].copy()

    X_tr, y_tr = get_feature_matrix(train_df)
    X_te, _ = get_feature_matrix(test_df)
    model = CalibratedGBTModel().fit(X_tr, y_tr)
    test_df["risk_score"] = model.predict_proba(X_te)

    high_cap = simulate_inspection_schedule(test_df, daily_budget_hours=6.0, inspection_duration_hours=2.0)
    low_cap = simulate_inspection_schedule(test_df, daily_budget_hours=2.0, inspection_duration_hours=2.0)

    assert low_cap.total_inspections_scheduled <= high_cap.total_inspections_scheduled
    assert low_cap.events_missed >= high_cap.events_missed
