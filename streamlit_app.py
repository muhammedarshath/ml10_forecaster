"""
ML-10: Workshop Machine Failure Forecaster — Full Interactive Streamlit Dashboard
Covers FR-01..FR-05, NFR-01..NFR-03, AT-01..AT-03, viva live replay & human override.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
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

if "audit_log" not in st.session_state:
    st.session_state.audit_log = []

st.title("ML-10: Workshop Machine Failure Forecaster")
st.caption(
    "Predictive Maintenance + Uncertainty | Advises inspection scheduling under sensor gaps, "
    "maintenance resets, severe class imbalance, and limited technician hours."
)
st.warning(
    "**Safety Notice (NFR-02):** Advisory only — recommends human inspection. "
    "Does **not** guarantee failure prevention or authorize automatic machine shutdown."
)

st.sidebar.header("Policy & Cost Controls")
horizon = st.sidebar.slider("Fault Horizon (hours)", 12, 48, 24, step=6)
budget = st.sidebar.slider("Daily Technician Budget (hours)", 2.0, 10.0, 4.0, step=1.0)
insp_duration = st.sidebar.slider("Inspection Duration (hours)", 1.0, 4.0, 2.0, step=0.5)
threshold = st.sidebar.slider("Alert Risk Threshold", 0.15, 0.80, 0.45, step=0.05)

with st.sidebar.expander("Cost Assumptions ($)", expanded=False):
    missed_cost = st.number_input("Missed Fault Cost ($)", min_value=100, max_value=10000, value=1000, step=100)
    insp_cost = st.number_input("Inspection Cost ($)", min_value=20, max_value=1000, value=120, step=20)

st.sidebar.divider()
st.sidebar.subheader("Offline Replay Upload (NFR-03)")
uploaded_csv = st.sidebar.file_uploader(
    "Upload a new machine trace CSV", type=["csv"], help="Must match the 9-column ML-10 schema."
)

st.sidebar.divider()
st.sidebar.markdown(
    "**Dataset Snapshot**\n"
    "- 8 machines (`M-01`–`M-08`)\n"
    "- `M-01`–`M-06`: Time-ordered train/test\n"
    "- `M-07`: Held-out machine\n"
    "- `M-08`: New machine (no fault history, `AT-02`)\n"
    "- Post-fault rows excluded (`NFR-01`)"
)


@st.cache_data(show_spinner="Running ML-10 forecasting pipeline...")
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

    X_all, _ = get_feature_matrix(feat_df)
    feat_df = feat_df.copy()
    feat_df["risk_score"] = gbt.predict_proba(X_all)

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
        gbt,
        eda,
        feat_df,
    )


(
    results_df,
    eval_comb,
    new_df,
    new_probs,
    known,
    gbt_model,
    eda,
    feat_df,
) = run_pipeline(float(horizon))

t_means, t_stds = gbt_model.feature_means_, gbt_model.feature_stds_

sched = simulate_inspection_schedule(
    eval_comb,
    daily_budget_hours=budget,
    inspection_duration_hours=insp_duration,
    min_risk_threshold=threshold,
    missed_fault_cost=float(missed_cost),
    inspection_cost=float(insp_cost),
)

replay_df = None
if uploaded_csv is not None:
    try:
        up_raw = pd.read_csv(uploaded_csv)
        required = {
            "machine_id", "timestamp", "operating_hours", "temperature",
            "vibration", "load", "maintenance_event", "fault_date", "censoring_flag",
        }
        missing = required - set(up_raw.columns)
        if missing:
            st.error(f"Uploaded CSV is missing required columns: {sorted(missing)}")
        else:
            replay_feat = prepare_features_and_targets(up_raw, horizon_hours=float(horizon))
            X_up, _ = get_feature_matrix(replay_feat)
            replay_feat["risk_score"] = gbt_model.predict_proba(X_up)
            replay_df = replay_feat
            st.success(f"Offline Replay loaded: {len(replay_df):,} pre-fault rows scored.")
    except Exception as exc:
        st.error(f"Could not process uploaded CSV: {exc}")

k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("Daily Budget", f"{budget:.0f} h")
k2.metric("Faults Caught", f"{sched.events_caught} / {sched.total_fault_events}")
k3.metric("Missed Events", sched.events_missed)
k4.metric("Unnecessary Checks", sched.unnecessary_inspections)
k5.metric("Total Cost", f"${sched.total_cost:,.0f}")

st.divider()

tab_overview, tab_alerts, tab_explorer, tab_models, tab_schedule, tab_audit = st.tabs([
    "Overview",
    "Actionable Alerts",
    "Machine Explorer",
    "Model & Errors",
    "Schedule & Cost",
    "Override & Audit",
])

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

    st.subheader("Requirements Traceability")
    req_df = pd.DataFrame([
        {"ID": "FR-01", "Requirement": "Event horizon, maintenance resets & at-risk labels", "Module": "src/features.py"},
        {"ID": "FR-02", "Requirement": "Usage-age baseline, Calibrated GBT & Hazard model", "Module": "src/models.py"},
        {"ID": "FR-03", "Requirement": "Time-ordered & held-out M-07 evaluation + false alarms/day", "Module": "src/evaluate.py"},
        {"ID": "FR-04", "Requirement": "Inspection scheduling under technician hours", "Module": "src/scheduler.py"},
        {"ID": "FR-05", "Requirement": "Actionable alerts with lead time, confidence & factors", "Module": "Alerts tab"},
        {"ID": "NFR-01", "Requirement": "Exclude post-fault rows from pre-fault features", "Module": "src/features.py"},
        {"ID": "NFR-02", "Requirement": "Advisory only — no guaranteed prevention claims", "Module": "Safety banner"},
        {"ID": "NFR-03", "Requirement": "Offline replay upload & human override audit log", "Module": "Override tab / cli.py"},
    ])
    st.dataframe(req_df, use_container_width=True, hide_index=True)

with tab_alerts:
    source_df = replay_df if replay_df is not None else eval_comb
    label = "Uploaded Replay CSV" if replay_df is not None else "Evaluation Fleet (Time-Test + M-07)"
    st.subheader(f"Actionable Alerts — {label}")

    alerts = build_actionable_alerts(
        source_df,
        source_df["risk_score"].to_numpy(),
        known_machines_with_history=known,
        train_means=t_means,
        train_stds=t_stds,
        horizon_hours=float(horizon),
        threshold=threshold,
    )

    if alerts:
        alert_df = pd.DataFrame([
            {
                "Machine": a.machine_id,
                "Timestamp": a.timestamp,
                "Risk": a.risk_score,
                "Est. Lead (h)": a.estimated_lead_hours,
                "Confidence": a.confidence_label,
                "Applicability": a.applicability_status,
                "Top Factors": " | ".join(a.key_factors),
            }
            for a in alerts[:30]
        ])
        st.dataframe(alert_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Alerts CSV",
            alert_df.to_csv(index=False).encode("utf-8"),
            file_name="ml10_alerts.csv",
            mime="text/csv",
        )
    else:
        st.info("No alerts above the selected threshold. Lower the slider in the sidebar.")

    st.divider()
    st.subheader("New Machine Check — M-08 (AT-02)")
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

with tab_explorer:
    st.subheader("Interactive Machine Sensor & Risk Explorer (AT-01)")
    machines = sorted(feat_df["machine_id"].unique().tolist())
    sel_machine = st.selectbox("Select Machine", machines, index=machines.index("M-07") if "M-07" in machines else 0)
    mdf = feat_df[feat_df["machine_id"] == sel_machine].sort_values("operating_hours")
    resets = int((mdf["maintenance_event"] == 1).sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Records", len(mdf))
    m2.metric("Maintenance Resets", resets)
    m3.metric("Peak Vibration", f"{mdf['vib_clean'].max():.2f} mm/s")
    m4.metric("Peak Risk Score", f"{mdf['risk_score'].max():.3f}")

    c1, c2 = st.columns(2)
    with c1:
        st.caption(f"{sel_machine} — Vibration & Temperature")
        st.line_chart(
            mdf.set_index("operating_hours")[["vib_clean", "temp_clean"]]
            .rename(columns={"vib_clean": "Vibration (mm/s)", "temp_clean": "Temperature (C)"})
        )
    with c2:
        st.caption(f"{sel_machine} — Predicted Risk Score")
        st.line_chart(
            mdf.set_index("operating_hours")[["risk_score"]]
            .rename(columns={"risk_score": "Risk Score"})
        )

with tab_models:
    st.subheader("Model Comparison (FR-02 / FR-03)")
    display_df = results_df.rename(columns={
        "split": "Split",
        "model": "Model",
        "pr_auc": "PR-AUC",
        "roc_auc": "ROC-AUC",
        "total_events": "Events",
        "events_caught": "Caught",
        "event_recall": "Event Recall",
        "median_lead_hours": "Lead (h)",
        "false_alarms_per_day": "False Alarms/Day",
    })
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    st.download_button(
        "Download Results Table CSV",
        display_df.to_csv(index=False).encode("utf-8"),
        file_name="ml10_results.csv",
        mime="text/csv",
    )

    st.subheader("Held-Out Machine (M-07) — PR-AUC & Event Recall")
    holdout_chart = (
        results_df[results_df["split"] == "Machine-Held-Out (M-07)"]
        .set_index("model")[["pr_auc", "event_recall"]]
        .rename(columns={"pr_auc": "PR-AUC", "event_recall": "Event Recall"})
    )
    st.bar_chart(holdout_chart)

    st.subheader("Error Analysis — 3 Concrete Examples (SRS Section 12)")
    ea_df = eval_comb.copy()
    ea_df["pred"] = (ea_df["risk_score"] >= threshold).astype(int)
    fps = ea_df[(ea_df["target_at_risk"] == 0) & (ea_df["pred"] == 1)].head(2)
    fns = ea_df[(ea_df["target_at_risk"] == 1) & (ea_df["pred"] == 0)].head(1)
    errs = pd.concat([fps, fns], ignore_index=True)
    if len(errs) > 0:
        errs["Error Type"] = errs.apply(
            lambda r: "False Positive" if r["target_at_risk"] == 0 else "False Negative", axis=1
        )
        st.dataframe(
            errs[["Error Type", "machine_id", "timestamp", "hours_since_maintenance", "vib_clean", "temp_clean", "risk_score"]],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("No false positives or false negatives at this threshold.")

with tab_schedule:
    st.subheader("Technician Capacity Trade-Off (FR-04 / AT-03)")
    tradeoff = []
    for b in [2.0, 4.0, 6.0, 8.0, 10.0]:
        s = simulate_inspection_schedule(
            eval_comb,
            daily_budget_hours=b,
            inspection_duration_hours=insp_duration,
            min_risk_threshold=threshold,
            missed_fault_cost=float(missed_cost),
            inspection_cost=float(insp_cost),
        )
        tradeoff.append({
            "Daily Budget (h)": b,
            "Inspections": s.total_inspections_scheduled,
            "Caught": s.events_caught,
            "Missed": s.events_missed,
            "Unnecessary": s.unnecessary_inspections,
            "Total Cost ($)": s.total_cost,
        })
    tradeoff_df = pd.DataFrame(tradeoff)
    st.dataframe(tradeoff_df, use_container_width=True, hide_index=True)
    st.line_chart(tradeoff_df.set_index("Daily Budget (h)")[["Missed", "Unnecessary"]])

    st.subheader(f"Scheduled Inspections (Budget = {budget:.0f} h/day)")
    if len(sched.schedule_df) > 0:
        st.dataframe(sched.schedule_df.head(30), use_container_width=True, hide_index=True)
        st.download_button(
            "Download Inspection Schedule CSV",
            sched.schedule_df.to_csv(index=False).encode("utf-8"),
            file_name="ml10_schedule.csv",
            mime="text/csv",
        )
    else:
        st.info("No inspections scheduled under the current settings.")

with tab_audit:
    st.subheader("Human Override & Event Audit Log (NFR-03)")
    st.caption("Record manual maintenance decisions directly in the dashboard (audit-logged for this session).")

    with st.form("override_form"):
        c1, c2, c3 = st.columns(3)
        o_machine = c1.selectbox("Machine ID", sorted(feat_df["machine_id"].unique().tolist()))
        o_action = c2.selectbox("Override Action", ["FORCE_INSPECT", "DISMISS_ALERT", "DEFER"])
        o_operator = c3.text_input("Operator Name", value="maintenance_lead")
        o_reason = st.text_input("Reason / Justification", placeholder="e.g., Audible bearing noise during walk-through")
        submitted = st.form_submit_button("Record Override")

    if submitted:
        if not o_reason.strip():
            st.error("Please enter a reason before recording an override.")
        else:
            st.session_state.audit_log.append({
                "logged_at_utc": datetime.now(timezone.utc).isoformat(),
                "machine_id": o_machine,
                "action": o_action,
                "operator": o_operator,
                "reason": o_reason.strip(),
            })
            st.success(f"Logged `{o_action}` for `{o_machine}`.")

    if st.session_state.audit_log:
        audit_df = pd.DataFrame(st.session_state.audit_log)
        st.dataframe(audit_df, use_container_width=True, hide_index=True)
        jsonl_bytes = "\n".join(json.dumps(r) for r in st.session_state.audit_log).encode("utf-8")
        st.download_button(
            "Download Audit Log (JSONL)",
            jsonl_bytes,
            file_name="audit_log.jsonl",
            mime="application/json",
        )
    else:
        st.info("No human overrides recorded yet in this session.")
