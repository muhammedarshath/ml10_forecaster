"""
ML-10: Workshop Machine Failure Forecaster — Premium Interactive Dashboard
Covers FR-01..FR-05, NFR-01..NFR-03, AT-01..AT-03, Fleet Health Wall,
Optimal Budget Finder, Live Risk Simulator, Offline Replay, and Audit Log.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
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
    page_title="ML-10 | Predictive Maintenance Command Center",
    page_icon="⚙️",
    layout="wide",
)

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(circle at top right, #162033 0%, #0b1120 45%, #070b14 100%);
      }
      .hero-box {
        background: linear-gradient(135deg, rgba(15,23,42,0.95) 0%, rgba(30,41,59,0.88) 60%, rgba(14,116,144,0.35) 100%);
        border: 1px solid rgba(56,189,248,0.28);
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 18px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.35);
      }
      .hero-pill {
        display: inline-block;
        background: rgba(56,189,248,0.16);
        color: #7dd3fc;
        border: 1px solid rgba(56,189,248,0.4);
        border-radius: 999px;
        padding: 3px 12px;
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 0.5px;
        margin-bottom: 10px;
      }
      .hero-title {
        font-size: 30px;
        font-weight: 800;
        color: #f8fafc;
        margin: 0 0 6px 0;
        line-height: 1.2;
      }
      .hero-sub { color: #cbd5e1; font-size: 14.5px; margin: 0; }
      .safety-strip {
        background: rgba(245,158,11,0.10);
        border-left: 4px solid #f59e0b;
        border-radius: 8px;
        padding: 10px 16px;
        color: #fde68a;
        font-size: 13.5px;
        margin-bottom: 18px;
      }
      .kpi-card {
        background: rgba(15,23,42,0.85);
        border: 1px solid rgba(148,163,184,0.20);
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 4px 16px rgba(0,0,0,0.22);
      }
      .kpi-label { color: #94a3b8; font-size: 12px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.4px; }
      .kpi-value { color: #f8fafc; font-size: 26px; font-weight: 800; margin-top: 4px; }
      .kpi-sub { color: #38bdf8; font-size: 11.5px; margin-top: 2px; }
      .machine-card {
        background: rgba(15,23,42,0.9);
        border-radius: 14px;
        padding: 14px 16px;
        margin-bottom: 12px;
        border: 1px solid rgba(148,163,184,0.22);
      }
      .m-critical { border-left: 5px solid #ef4444; }
      .m-watch    { border-left: 5px solid #f59e0b; }
      .m-healthy  { border-left: 5px solid #10b981; }
      .m-new      { border-left: 5px solid #38bdf8; }
      .m-title { font-size: 16px; font-weight: 700; color: #f8fafc; }
      .m-badge { font-size: 11px; font-weight: 700; padding: 2px 8px; border-radius: 999px; float: right; }
      .b-critical { background: rgba(239,68,68,0.2); color: #fca5a5; }
      .b-watch    { background: rgba(245,158,11,0.2); color: #fcd34d; }
      .b-healthy  { background: rgba(16,185,129,0.2); color: #6ee7b7; }
      .b-new      { background: rgba(56,189,248,0.2); color: #7dd3fc; }
      .m-meta { color: #cbd5e1; font-size: 12.5px; margin-top: 8px; line-height: 1.5; }
      .pipe-step {
        background: rgba(30,41,59,0.75);
        border: 1px solid rgba(56,189,248,0.25);
        border-radius: 10px;
        padding: 12px;
        text-align: center;
        color: #e2e8f0;
        font-size: 13px;
      }
    </style>
    """,
    unsafe_allow_html=True,
)

if "audit_log" not in st.session_state:
    st.session_state.audit_log = []

banner_path = Path("assets/ml10_hero_banner.jpg")
if not banner_path.exists():
    banner_path = Path("assets/ml10_hero_banner.png")

st.markdown(
    """
    <div class="hero-box">
      <div class="hero-pill">ML-10 • PREDICTIVE MAINTENANCE &amp; UNCERTAINTY</div>
      <div class="hero-title">Workshop Machine Failure Forecaster</div>
      <p class="hero-sub">
        Fleet health monitoring, reset-aware failure prediction, uncertainty &amp; applicability limits,
        and cost-optimal technician scheduling in one command center.
      </p>
    </div>
    """,
    unsafe_allow_html=True,
)
if banner_path.exists():
    st.image(str(banner_path), use_container_width=True)

st.markdown(
    """
    <div class="safety-strip">
      <strong>Safety &amp; Scope Notice (NFR-02):</strong>
      This system is <em>advisory only</em> — it recommends human inspection. It does
      <strong>not</strong> guarantee failure prevention and does <strong>not</strong> authorize automatic machine shutdown.
    </div>
    """,
    unsafe_allow_html=True,
)

st.sidebar.header("⚙️ Policy & Cost Controls")
horizon = st.sidebar.slider("Fault Horizon (hours)", 12, 48, 24, step=6)
budget = st.sidebar.slider("Daily Technician Budget (hours)", 2.0, 10.0, 4.0, step=1.0)
insp_duration = st.sidebar.slider("Inspection Duration (hours)", 1.0, 4.0, 2.0, step=0.5)
threshold = st.sidebar.slider("Alert Risk Threshold", 0.15, 0.80, 0.45, step=0.05)

with st.sidebar.expander("💰 Cost Assumptions ($)", expanded=False):
    missed_cost = st.number_input("Missed Fault Cost ($)", 100, 10000, 1000, step=100)
    insp_cost = st.number_input("Inspection Cost ($)", 20, 1000, 120, step=20)

st.sidebar.divider()
st.sidebar.subheader("📂 Offline Replay Upload (NFR-03)")
uploaded_csv = st.sidebar.file_uploader(
    "Upload a new machine trace CSV", type=["csv"], help="9-column ML-10 schema."
)

st.sidebar.divider()
st.sidebar.markdown(
    "**Fleet Split**\n"
    "- `M-01`–`M-06`: Time-ordered train/test\n"
    "- `M-07`: Held-out machine\n"
    "- `M-08`: New machine (`AT-02`)\n"
    "- Post-fault rows excluded (`NFR-01`)"
)


@st.cache_data(show_spinner="Training ML-10 models & scoring fleet...")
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
            evaluate_predictions(time_test_df, m.predict_proba(X_tm), m.name, "Time-Ordered (M-01..M-06)")
        )
        eval_rows.append(
            evaluate_predictions(holdout_df, m.predict_proba(X_ho), m.name, "Machine-Held-Out (M-07)")
        )

    eval_comb = pd.concat([time_test_df, holdout_df], ignore_index=True)
    X_comb, _ = get_feature_matrix(eval_comb)
    eval_comb["risk_score"] = gbt.predict_proba(X_comb)

    feat_df = feat_df.copy()
    X_all, _ = get_feature_matrix(feat_df)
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
    return pd.DataFrame(eval_rows), eval_comb, new_df, new_probs, known, gbt, eda, feat_df


results_df, eval_comb, new_df, new_probs, known, gbt_model, eda, feat_df = run_pipeline(float(horizon))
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
            st.error(f"Missing required columns: {sorted(missing)}")
        else:
            replay_feat = prepare_features_and_targets(up_raw, horizon_hours=float(horizon))
            X_up, _ = get_feature_matrix(replay_feat)
            replay_feat["risk_score"] = gbt_model.predict_proba(X_up)
            replay_df = replay_feat
            st.success(f"Offline Replay loaded: {len(replay_df):,} pre-fault rows scored.")
    except Exception as exc:
        st.error(f"Could not process CSV: {exc}")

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
best_row = tradeoff_df.loc[tradeoff_df["Total Cost ($)"].idxmin()]

def kpi_html(label: str, value: str, sub: str) -> str:
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>'
    )

k1, k2, k3, k4, k5 = st.columns(5)
k1.markdown(kpi_html("Daily Budget", f"{budget:.0f} h", f"Optimal: {best_row['Daily Budget (h)']:.0f} h/day"), unsafe_allow_html=True)
k2.markdown(kpi_html("Faults Caught", f"{sched.events_caught} / {sched.total_fault_events}", "Event-level recall"), unsafe_allow_html=True)
k3.markdown(kpi_html("Missed Events", f"{sched.events_missed}", f"Cost: ${missed_cost:,} each"), unsafe_allow_html=True)
k4.markdown(kpi_html("Unnecessary", f"{sched.unnecessary_inspections}", f"Cost: ${insp_cost:,} each"), unsafe_allow_html=True)
k5.markdown(kpi_html("Total Cost", f"${sched.total_cost:,.0f}", f"Best possible: ${best_row['Total Cost ($)']:,.0f}"), unsafe_allow_html=True)

st.write("")

tabs = st.tabs([
    "🏭 Fleet Health Wall",
    "🚨 Actionable Alerts",
    "📈 Machine Explorer",
    "🧪 Live Risk Simulator",
    "📊 Models & Errors",
    "🗓️ Schedule Optimizer",
    "📝 Override & Audit",
    "ℹ️ Architecture & Info",
])

with tabs[0]:
    st.subheader("Live Fleet Health Status")
    st.caption("Peak recent risk snapshot across all 8 workshop machines. `M-08` is explicitly marked for limited applicability (`AT-02`).")

    cols = st.columns(4)
    machines_list = sorted(feat_df["machine_id"].unique().tolist())
    for idx, mid in enumerate(machines_list):
        mdf = feat_df[feat_df["machine_id"] == mid]
        latest = mdf.iloc[-1]
        peak_risk = float(mdf["risk_score"].tail(48).max())
        resets = int((mdf["maintenance_event"] == 1).sum())

        if mid not in known:
            card_cls, badge_cls, status_lbl = "m-new", "b-new", "NEW / LIMITED"
        elif peak_risk >= 0.65:
            card_cls, badge_cls, status_lbl = "m-critical", "b-critical", "CRITICAL"
        elif peak_risk >= 0.35:
            card_cls, badge_cls, status_lbl = "m-watch", "b-watch", "WATCH"
        else:
            card_cls, badge_cls, status_lbl = "m-healthy", "b-healthy", "HEALTHY"

        cols[idx % 4].markdown(
            f"""
            <div class="machine-card {card_cls}">
              <span class="m-badge {badge_cls}">{status_lbl}</span>
              <div class="m-title">⚙️ {mid}</div>
              <div class="m-meta">
                Latest Vib: <b>{latest['vib_clean']:.2f} mm/s</b><br>
                Latest Temp: <b>{latest['temp_clean']:.1f} °C</b><br>
                Recent Peak Risk: <b>{peak_risk:.3f}</b><br>
                Maint. Resets: <b>{resets}</b>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.divider()
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Pre-Fault Rows", f"{eda['pre_fault_rows']:,}")
    c2.metric("Post-Fault Excluded (NFR-01)", eda["post_fault_excluded"])
    c3.metric("At-Risk Class Rate", f"{eda['at_risk_pct']}%")
    c4.metric("Vibration Missing Rate", f"{eda['vib_missing_pct']}%")

with tabs[1]:
    source_df = replay_df if replay_df is not None else eval_comb
    label = "Uploaded Replay CSV" if replay_df is not None else "Evaluation Fleet (Time-Test + M-07)"
    st.subheader(f"Actionable Inspection Alerts — {label}")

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
            "⬇️ Download Alerts CSV",
            alert_df.to_csv(index=False).encode("utf-8"),
            file_name="ml10_alerts.csv",
            mime="text/csv",
        )
    else:
        st.info("No alerts above the selected threshold. Lower the slider in the sidebar.")

    st.divider()
    st.subheader("New Machine Check — M-08 (AT-02)")
    new_alerts = build_actionable_alerts(
        new_df.tail(5), new_probs[-5:], known, t_means, t_stds, float(horizon), 0.0
    )
    if new_alerts:
        na = new_alerts[0]
        st.info(
            f"**Machine:** `{na.machine_id}` | **Latest Risk:** `{na.risk_score:.3f}` | "
            f"**Confidence:** `{na.confidence_label}` | **Status:** {na.applicability_status}"
        )

with tabs[2]:
    st.subheader("Sensor Trajectory & Maintenance Reset Overlay (AT-01)")
    sel_machine = st.selectbox("Select Machine", machines_list, index=machines_list.index("M-01") if "M-01" in machines_list else 0)
    mdf = feat_df[feat_df["machine_id"] == sel_machine].sort_values("operating_hours")
    resets_df = mdf[mdf["maintenance_event"] == 1]

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(11, 5.8), sharex=True)
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#111827")
        ax.tick_params(colors="#cbd5e1")
        ax.grid(color="#334155", alpha=0.35, linestyle="--")
        for spine in ax.spines.values():
            spine.set_color("#334155")

    ax1.plot(mdf["operating_hours"], mdf["vib_clean"], color="#38bdf8", linewidth=1.6, label="Vibration (mm/s)")
    for _, r in resets_df.iterrows():
        ax1.axvline(r["operating_hours"], color="#10b981", linestyle="--", alpha=0.85, linewidth=1.3, label="Maintenance Reset")
    handles, labels = ax1.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax1.legend(by_label.values(), by_label.keys(), facecolor="#0f172a", labelcolor="#f8fafc", loc="upper left")
    ax1.set_title(f"{sel_machine} — Vibration & Maintenance Resets", color="#f8fafc", fontsize=12)
    ax1.set_ylabel("Vibration (mm/s)", color="#cbd5e1")

    ax2.plot(mdf["operating_hours"], mdf["risk_score"], color="#f97316", linewidth=1.6, label="Predicted Fault Risk")
    ax2.axhline(threshold, color="#ef4444", linestyle=":", linewidth=1.4, label=f"Threshold ({threshold:.2f})")
    ax2.set_ylim(-0.02, 1.05)
    ax2.legend(facecolor="#0f172a", labelcolor="#f8fafc", loc="upper left")
    ax2.set_title(f"{sel_machine} — Predicted Near-Term Fault Risk", color="#f8fafc", fontsize=12)
    ax2.set_xlabel("Cumulative Operating Hours", color="#cbd5e1")
    ax2.set_ylabel("Risk Score", color="#cbd5e1")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

with tabs[3]:
    st.subheader("🧪 Interactive What-If Risk Simulator")
    st.caption("Adjust sensor readings live during your presentation to see how the Calibrated GBT model responds.")

    s1, s2 = st.columns(2)
    with s1:
        sim_hrs = st.slider("Hours Since Maintenance", 0.0, 350.0, 180.0, 5.0)
        sim_vib = st.slider("Vibration (mm/s)", 1.0, 5.5, 2.45, 0.05)
        sim_temp = st.slider("Temperature (°C)", 40.0, 80.0, 56.0, 0.5)
    with s2:
        sim_load = st.slider("Machine Load (0.2–1.0)", 0.20, 1.00, 0.70, 0.05)
        sim_is_new = st.checkbox("Treat as New Machine (No Failure History / AT-02)", value=False)
        sim_missing = st.checkbox("Simulate Vibration Sensor Gap", value=False)

    x_sim = np.array([[
        sim_hrs, sim_hrs + 200.0, sim_load, sim_temp, sim_vib,
        0.0, 1.0 if sim_missing else 0.0,
        sim_temp - 0.5, sim_vib - 0.05,
        0.18 if sim_vib > 2.2 else 0.08,
        max(0.0, (sim_temp - 48.0) * 0.25),
        max(0.0, (sim_vib - 1.7) * 0.35),
        sim_vib / max(sim_load, 0.15),
        sim_vib - 0.08,
    ]], dtype=float)

    sim_prob = float(gbt_model.predict_proba(x_sim)[0])
    sim_lead = max(1.0, round(float(horizon) * (1.0 - min(sim_prob, 0.95)), 1))

    r1, r2, r3 = st.columns(3)
    r1.metric("Predicted Risk Score", f"{sim_prob:.3f}")
    r2.metric("Estimated Lead Time", f"~{sim_lead} h")
    if sim_is_new:
        r3.metric("Applicability", "LIMITED (AT-02)")
        st.warning("New machine has no failure history — model reports **LOW_EPISTEMIC_CONFIDENCE** instead of certainty.")
    elif sim_prob >= threshold:
        r3.metric("Recommendation", "INSPECT NOW")
        st.error(f"Risk ({sim_prob:.3f}) exceeds threshold ({threshold:.2f}). Recommend scheduling human inspection.")
    else:
        r3.metric("Recommendation", "MONITOR")
        st.success(f"Risk ({sim_prob:.3f}) is below threshold ({threshold:.2f}). Continue routine monitoring.")

with tabs[4]:
    st.subheader("Model Comparison (FR-02 / FR-03)")
    display_df = results_df.rename(columns={
        "split": "Split", "model": "Model", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC",
        "total_events": "Events", "events_caught": "Caught", "event_recall": "Event Recall",
        "median_lead_hours": "Lead (h)", "false_alarms_per_day": "False Alarms/Day",
    })
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    st.download_button(
        "⬇️ Download Results CSV",
        display_df.to_csv(index=False).encode("utf-8"),
        file_name="ml10_results.csv",
        mime="text/csv",
    )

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
            use_container_width=True, hide_index=True,
        )
    else:
        st.info("No false positives or false negatives at this threshold.")

with tabs[5]:
    st.subheader("Optimal Technician Capacity Finder (FR-04 / AT-03)")
    st.success(
        f"**Recommended Budget:** **{best_row['Daily Budget (h)']:.0f} h/day** minimizes total cost at "
        f"**${best_row['Total Cost ($)']:,.0f}** (catching {int(best_row['Caught'])}/{sched.total_fault_events} faults "
        f"with {int(best_row['Missed'])} missed and {int(best_row['Unnecessary'])} unnecessary checks)."
    )
    st.dataframe(tradeoff_df, use_container_width=True, hide_index=True)
    st.line_chart(tradeoff_df.set_index("Daily Budget (h)")[["Missed", "Unnecessary"]])

    st.subheader(f"Scheduled Inspections (Budget = {budget:.0f} h/day)")
    if len(sched.schedule_df) > 0:
        st.dataframe(sched.schedule_df.head(30), use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Schedule CSV",
            sched.schedule_df.to_csv(index=False).encode("utf-8"),
            file_name="ml10_schedule.csv",
            mime="text/csv",
        )
    else:
        st.info("No inspections scheduled under current settings.")

with tabs[6]:
    st.subheader("Human Override & Audit Log (NFR-03)")
    with st.form("override_form"):
        c1, c2, c3 = st.columns(3)
        o_machine = c1.selectbox("Machine ID", machines_list)
        o_action = c2.selectbox("Action", ["FORCE_INSPECT", "DISMISS_ALERT", "DEFER"])
        o_operator = c3.text_input("Operator", value="maintenance_lead")
        o_reason = st.text_input("Reason / Justification", placeholder="e.g., Bearing noise heard during check")
        submitted = st.form_submit_button("Record Override")

    if submitted:
        if not o_reason.strip():
            st.error("Please provide a reason.")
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
        st.dataframe(pd.DataFrame(st.session_state.audit_log), use_container_width=True, hide_index=True)
        jsonl_bytes = "\n".join(json.dumps(r) for r in st.session_state.audit_log).encode("utf-8")
        st.download_button("⬇️ Download Audit Log (JSONL)", jsonl_bytes, file_name="audit_log.jsonl", mime="application/json")
    else:
        st.info("No overrides recorded yet in this session.")

with tabs[7]:
    st.subheader("System Pipeline Architecture")
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.markdown('<div class="pipe-step"><b>1. Telemetry</b><br>8 machines, sensor gaps, resets</div>', unsafe_allow_html=True)
    a2.markdown('<div class="pipe-step"><b>2. Leakage Guard</b><br>Exclude post-fault rows (NFR-01)</div>', unsafe_allow_html=True)
    a3.markdown('<div class="pipe-step"><b>3. Reset Features</b><br>Causal ffill &amp; rolling stats (AT-01)</div>', unsafe_allow_html=True)
    a4.markdown('<div class="pipe-step"><b>4. 3 Models</b><br>Baseline, Cal. GBT, Hazard (FR-02)</div>', unsafe_allow_html=True)
    a5.markdown('<div class="pipe-step"><b>5. Decisions</b><br>Alerts, schedule &amp; audit (FR-04/05)</div>', unsafe_allow_html=True)

    st.write("")
    st.subheader("Requirements Traceability Matrix")
    req_df = pd.DataFrame([
        {"ID": "FR-01", "Description": "Event horizon, maintenance resets & at-risk labels", "Module": "src/features.py"},
        {"ID": "FR-02", "Description": "Usage-age baseline, Calibrated GBT & Hazard model", "Module": "src/models.py"},
        {"ID": "FR-03", "Description": "Time-ordered & held-out M-07 evaluation + false alarms/day", "Module": "src/evaluate.py"},
        {"ID": "FR-04", "Description": "Inspection scheduling under technician hours", "Module": "src/scheduler.py"},
        {"ID": "FR-05", "Description": "Actionable alerts with lead time, confidence & factors", "Module": "Alerts tab"},
        {"ID": "NFR-01", "Description": "Exclude post-fault rows from pre-fault features", "Module": "src/features.py"},
        {"ID": "NFR-02", "Description": "Advisory only — no guaranteed prevention claims", "Module": "Safety banner"},
        {"ID": "NFR-03", "Description": "Offline replay upload & human override audit log", "Module": "Override tab / cli.py"},
        {"ID": "AT-01", "Description": "Maintenance resets vibration rolling boundary", "Module": "tests/test_acceptance.py"},
        {"ID": "AT-02", "Description": "New machine M-08 states applicability limits", "Module": "tests/test_acceptance.py"},
        {"ID": "AT-03", "Description": "Reduced technician capacity trade-off recalculation", "Module": "tests/test_acceptance.py"},
    ])
    st.dataframe(req_df, use_container_width=True, hide_index=True)
