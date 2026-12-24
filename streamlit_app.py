"""
ML-10: Workshop Machine Failure Forecaster — Clean Streamlit Dashboard
Simple, viva-ready UI covering FR-01..FR-05, NFR-01..NFR-03, and AT-01..AT-03.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_generator import SimulatorConfig, simulate_workshop_fleet
from src.features import prepare_features_and_targets, get_feature_matrix
from src.models import (
    UsageAgeBaseline,
    CalibratedGBTModel,
    DiscreteHazardModel,
    build_actionable_alerts,
)
from src.scheduler import simulate_inspection_schedule
from src.evaluate import evaluate_predictions

st.set_page_config(
    page_title="ML-10 Workshop Machine Failure Forecaster",
    layout="wide",
)

st.title("ML-10: Workshop Machine Failure Forecaster")
st.caption(
    "Predictive Maintenance + Uncertainty | Advises inspection scheduling under sensor gaps, "
    "maintenance resets, severe class imbalance, and limited technician hours."
)
st.warning(
    "**Safety Notice (NFR-02):** Advisory only — recommends human inspection. "
    "Does **not** guarantee failure prevention or authorize automatic machine shutdown."
)

st.sidebar.header("Policy Controls")
horizon = st.sidebar.slider("Fault Horizon (hours)", 12, 48, 24, step=6)
budget = st.sidebar.slider("Daily Technician Budget (hours)", 2.0, 8.0, 4.0, step=1.0)
threshold = st.sidebar.slider("Alert Risk Threshold", 0.15, 0.80, 0.45, step=0.05)
st.sidebar.divider()
st.sidebar.markdown(
    "**Dataset Snapshot**\n"
    "- 8 workshop machines (`M-01`–`M-08`)\n"
    "- `M-01`–`M-06`: Time-ordered train/test\n"
    "- `M-07`: Held-out machine\n"
    "- `M-08`: New machine (no fault history, `AT-02`)\n"
    "- Post-fault rows excluded (`NFR-01`)"
)


@st.cache_data(show_spinner="Running forecasting pipeline...")
def run_pipeline(horizon_hours: float):
    raw_df = simulate_workshop_fleet(
        SimulatorConfig(seed=42, n_days=120, missing_rate=0.04, horizon_hours=horizon_hours)
    )
    feat_df = prepare_features_and_targets(
        raw_df, horizon_hours=horizon_hours, exclude_post_fault=True
    )

    fleet_hist = feat_df[
        feat_df["machine_id"].isin(["M-01", "M-02", "M-03", "M-04", "M-05", "M-06"])
    ].copy()
    cutoff = fleet_hist["timestamp"].quantile(0.70)
    train_df = fleet_hist[fleet_hist["timestamp"] <= cutoff].copy()
    time_test_df = fleet_hist[fleet_hist["timestamp"] > cutoff].copy()
    holdout_df = feat_df[feat_df["machine_id"] == "M-07"].copy()
    new_df = feat_df[feat_df["machine_id"] == "M-08"].copy()

    X_tr, y_tr = get_feature_matrix(train_df)
    X_tm, _ = get_feature_matrix(time_test_df)
    X_ho, _ = get_feature_matrix(holdout_df)

    baseline = UsageAgeBaseline().fit(X_tr, y_tr)
    gbt = CalibratedGBTModel().fit(X_tr, y_tr)
    hazard = DiscreteHazardModel().fit(X_tr, y_tr)

    eval_rows = []
    for m in [baseline, gbt, hazard]:
        eval_rows.append(
            evaluate_predictions(
                time_test_df, m.predict_proba(X_tm), m.name, "Time-Ordered (M-01..M-06)"
            )
        )
        eval_rows.append(
            evaluate_predictions(
                holdout_df, m.predict_proba(X_ho), m.name, "Machine-Held-Out (M-07)"
            )
        )

    eval_comb = pd.concat([time_test_df, holdout_df], ignore_index=True)
    X_comb, _ = get_feature_matrix(eval_comb)
    eval_comb["risk_score"] = gbt.predict_proba(X_comb)

    known = set(train_df[train_df["censoring_flag"] == 0]["machine_id"].unique())
    X_new, _ = get_feature_matrix(new_df)
    new_probs = gbt.predict_proba(X_new)

    eda = {
        "raw_rows": len(raw_df),
        "pre_fault_rows": len(feat_df),
        "post_fault_excluded": len(raw_df) - len(feat_df),
        "at_risk_pct": round(float(feat_df["target_at_risk"].mean()) * 100, 2),
        "temp_missing_pct": round(float(raw_df["temperature"].isna().mean()) * 100, 2),
        "vib_missing_pct": round(float(raw_df["vibration"].isna().mean()) * 100, 2),
    }

    return (
        pd.DataFrame(eval_rows),
        eval_comb,
        new_df,
        new_probs,
        known,
        gbt.feature_means_,
        gbt.feature_stds_,
        eda,
        feat_df,
    )


(
    results_df,
    eval_comb,
    new_df,
    new_probs,
    known,
    t_means,
    t_stds,
    eda,
    feat_df,
) = run_pipeline(float(horizon))

sched = simulate_inspection_schedule(
    eval_comb,
    daily_budget_hours=budget,
    inspection_duration_hours=2.0,
    min_risk_threshold=threshold,
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Daily Budget", f"{budget:.0f} h")
k2.metric("Faults Caught", f"{sched.events_caught} / {sched.total_fault_events}")
k3.metric("Missed Events", sched.events_missed)
k4.metric("Unnecessary Checks", sched.unnecessary_inspections)
k5.metric("Total Cost", f"${sched.total_cost:,.0f}")

st.divider()

tab_overview, tab_alerts, tab_models, tab_schedule = st.tabs(
    ["Overview", "Actionable Alerts", "Model Results", "Schedule & Charts"]
)

with tab_overview:
    st.subheader("Project Summary")
    st.write(
        "This prototype forecasts near-term workshop machine faults within a configurable "
        "**operating-hours horizon**. It handles missing sensor readings, resets rolling features "
        "after maintenance (`AT-01`), flags new machines with no failure history (`AT-02`), and "
        "schedules inspections within limited technician hours (`AT-03`)."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pre-Fault Rows", f"{eda['pre_fault_rows']:,}")
    c2.metric("Post-Fault Excluded", eda["post_fault_excluded"])
    c3.metric("At-Risk Rate", f"{eda['at_risk_pct']}%")
    c4.metric("Vibration Missing", f"{eda['vib_missing_pct']}%")

    st.subheader("Requirements Covered")
    req_df = pd.DataFrame(
        [
            {"ID": "FR-01", "Feature": "Event horizon, maintenance resets & at-risk labels", "Where": "features.py"},
            {"ID": "FR-02", "Feature": "Compare Baseline, Calibrated GBT & Hazard model", "Where": "models.py"},
            {"ID": "FR-03", "Feature": "Time-ordered & held-out M-07 evaluation", "Where": "evaluate.py"},
            {"ID": "FR-04", "Feature": "Inspection scheduling under technician hours", "Where": "scheduler.py"},
            {"ID": "FR-05", "Feature": "Actionable alerts with lead time & key factors", "Where": "Actionable Alerts tab"},
            {"ID": "NFR-01", "Feature": "Exclude post-fault measurements (no leakage)", "Where": "features.py"},
            {"ID": "NFR-02", "Feature": "Advisory only — no auto shutdown claims", "Where": "Safety banner"},
            {"ID": "NFR-03", "Feature": "Offline replay & human override audit log", "Where": "cli.py"},
        ]
    )
    st.dataframe(req_df, use_container_width=True, hide_index=True)

with tab_alerts:
    st.subheader("Actionable Inspection Alerts (FR-05)")
    st.caption(
        "Showing highest-risk pre-fault windows across evaluation machines with estimated lead time, "
        "confidence label, applicability status, and top contributing sensor factors."
    )

    alerts = build_actionable_alerts(
        eval_comb,
        eval_comb["risk_score"].to_numpy(),
        known_machines_with_history=known,
        train_means=t_means,
        train_stds=t_stds,
        horizon_hours=float(horizon),
        threshold=threshold,
    )

    if alerts:
        alert_df = pd.DataFrame(
            [
                {
                    "Machine": a.machine_id,
                    "Timestamp": a.timestamp,
                    "Risk": a.risk_score,
                    "Est. Lead (h)": a.estimated_lead_hours,
                    "Confidence": a.confidence_label,
                    "Applicability": a.applicability_status,
                    "Top Factors": " | ".join(a.key_factors),
                }
                for a in alerts[:25]
            ]
        )
        st.dataframe(alert_df, use_container_width=True, hide_index=True)
    else:
        st.info("No alerts above the selected threshold. Lower the slider in the sidebar.")

    st.divider()
    st.subheader("New Machine Check — M-08 (AT-02)")
    st.caption(
        "Machine `M-08` has no prior failure history. Instead of claiming certainty, the system "
        "explicitly reports limited applicability and low epistemic confidence."
    )
    new_alerts = build_actionable_alerts(
        new_df.tail(5),
        new_probs[-5:],
        known_machines_with_history=known,
        train_means=t_means,
        train_stds=t_stds,
        horizon_hours=float(horizon),
        threshold=0.0,
    )
    if new_alerts:
        na = new_alerts[0]
        st.info(
            f"**Machine:** `{na.machine_id}` | **Latest Risk:** `{na.risk_score:.3f}` | "
            f"**Confidence:** `{na.confidence_label}` | **Status:** {na.applicability_status}"
        )

with tab_models:
    st.subheader("Model Comparison (FR-02 / FR-03)")
    display_df = results_df.rename(
        columns={
            "split": "Split",
            "model": "Model",
            "pr_auc": "PR-AUC",
            "roc_auc": "ROC-AUC",
            "total_events": "Events",
            "events_caught": "Caught",
            "event_recall": "Event Recall",
            "median_lead_hours": "Lead (h)",
            "false_alarms_per_day": "False Alarms/Day",
        }
    )
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.subheader("Held-Out Machine (M-07) — PR-AUC by Model")
    holdout_chart = (
        results_df[results_df["split"] == "Machine-Held-Out (M-07)"]
        .set_index("model")[["pr_auc", "event_recall"]]
        .rename(columns={"pr_auc": "PR-AUC", "event_recall": "Event Recall"})
    )
    st.bar_chart(holdout_chart)

    st.info(
        "**Takeaway:** Both ML models substantially outperform the Usage-Age Baseline on PR-AUC "
        "and reduce false alarms/day while maintaining full event-level recall on held-out machine `M-07`."
    )

with tab_schedule:
    st.subheader("Technician Capacity Trade-Off (FR-04 / AT-03)")
    tradeoff = []
    for b in [2.0, 4.0, 6.0, 8.0]:
        s = simulate_inspection_schedule(
            eval_comb,
            daily_budget_hours=b,
            inspection_duration_hours=2.0,
            min_risk_threshold=threshold,
        )
        tradeoff.append(
            {
                "Daily Budget (h)": b,
                "Inspections": s.total_inspections_scheduled,
                "Caught": s.events_caught,
                "Missed": s.events_missed,
                "Unnecessary": s.unnecessary_inspections,
                "Total Cost ($)": s.total_cost,
            }
        )
    tradeoff_df = pd.DataFrame(tradeoff)
    st.dataframe(tradeoff_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.caption("Missed vs. Unnecessary Inspections by Daily Budget")
        st.line_chart(
            tradeoff_df.set_index("Daily Budget (h)")[["Missed", "Unnecessary"]]
        )
    with c2:
        st.caption("Sample Machine Trace: M-01 Vibration Over Operating Hours")
        m1 = feat_df[feat_df["machine_id"] == "M-01"].head(300).set_index("operating_hours")[
            ["vib_clean"]
        ].rename(columns={"vib_clean": "Vibration (mm/s)"})
        st.line_chart(m1)
