from pathlib import Path
import pandas as pd
import streamlit as st

from src.data_generator import SimulatorConfig, simulate_workshop_fleet
from src.features import prepare_features_and_targets, get_feature_matrix
from src.models import UsageAgeBaseline, CalibratedGBTModel, DiscreteHazardModel, build_actionable_alerts
from src.scheduler import simulate_inspection_schedule
from src.evaluate import evaluate_predictions

st.set_page_config(page_title="ML-10 Workshop Machine Failure Forecaster", layout="wide")
st.title("ML-10: Workshop Machine Failure Forecaster")
st.warning(
    "**Safety & Scope Notice (NFR-02):** Advisory only — recommends human inspection. "
    "Does **not** guarantee failure prevention or authorize automatic shutdown."
)

# Sidebar controls (FR-04, AT-03, viva live variation)
st.sidebar.header("Simulation & Policy Controls")
horizon = st.sidebar.slider("Fault Horizon (hours)", 12, 48, 24, step=6)
budget = st.sidebar.slider("Daily Technician Budget (hours)", 2.0, 8.0, 4.0, step=1.0)
threshold = st.sidebar.slider("Alert Risk Threshold", 0.20, 0.80, 0.45, step=0.05)

@st.cache_data
def run_pipeline(horizon_hours: float):
    raw_df = simulate_workshop_fleet(SimulatorConfig(seed=42, n_days=120, horizon_hours=horizon_hours))
    feat_df = prepare_features_and_targets(raw_df, horizon_hours=horizon_hours, exclude_post_fault=True)
    fleet_hist = feat_df[feat_df["machine_id"].isin(["M-01","M-02","M-03","M-04","M-05","M-06"])].copy()
    cutoff = fleet_hist["timestamp"].quantile(0.70)
    train_df = fleet_hist[fleet_hist["timestamp"] <= cutoff].copy()
    time_test_df = fleet_hist[fleet_hist["timestamp"] > cutoff].copy()
    holdout_df = feat_df[feat_df["machine_id"] == "M-07"].copy()
    new_df = feat_df[feat_df["machine_id"] == "M-08"].copy()

    X_tr, y_tr = get_feature_matrix(train_df)
    X_tm, _ = get_feature_matrix(time_test_df)
    X_ho, _ = get_feature_matrix(holdout_df)

    models = [
        UsageAgeBaseline().fit(X_tr, y_tr),
        CalibratedGBTModel().fit(X_tr, y_tr),
        DiscreteHazardModel().fit(X_tr, y_tr),
    ]
    rows = []
    for m in models:
        rows.append(evaluate_predictions(time_test_df, m.predict_proba(X_tm), m.name, "Time-Ordered (M-01..M-06)"))
        rows.append(evaluate_predictions(holdout_df, m.predict_proba(X_ho), m.name, "Machine-Held-Out (M-07)"))

    gbt = models[1]
    eval_comb = pd.concat([time_test_df, holdout_df], ignore_index=True)
    X_comb, _ = get_feature_matrix(eval_comb)
    eval_comb["risk_score"] = gbt.predict_proba(X_comb)

    known = set(train_df[train_df["censoring_flag"] == 0]["machine_id"].unique())
    pool = pd.concat([holdout_df.tail(150), new_df.tail(30)], ignore_index=True)
    X_pool, _ = get_feature_matrix(pool)
    pool_probs = gbt.predict_proba(X_pool)

    return pd.DataFrame(rows), eval_comb, pool, pool_probs, known, gbt.feature_means_, gbt.feature_stds_

results_df, eval_comb, pool, pool_probs, known, t_means, t_stds = run_pipeline(float(horizon))
sched = simulate_inspection_schedule(eval_comb, daily_budget_hours=budget, inspection_duration_hours=2.0)

c1, c2, c3, c4 = st.columns(4)
c1.metric("Daily Budget", f"{budget:.0f} h")
c2.metric("Faults Caught", f"{sched.events_caught} / {sched.total_fault_events}")
c3.metric("Missed Events", sched.events_missed)
c4.metric("Total Cost", f"${sched.total_cost:,.0f}")

st.subheader("Model Comparison (FR-02 / FR-03)")
st.dataframe(results_df, use_container_width=True)

st.subheader("Actionable Alerts (FR-05 / AT-02)")
alerts = build_actionable_alerts(pool, pool_probs, known, t_means, t_stds, float(horizon), threshold)
if alerts:
    st.dataframe(pd.DataFrame([a.__dict__ for a in alerts[:30]]), use_container_width=True)
else:
    st.info("No alerts above the selected threshold.")

st.subheader("Technician Capacity Trade-Off (FR-04 / AT-03)")
tradeoff = []
for b in [2.0, 4.0, 6.0, 8.0]:
    s = simulate_inspection_schedule(eval_comb, daily_budget_hours=b, inspection_duration_hours=2.0)
    tradeoff.append({"budget_hours": b, "caught": s.events_caught, "missed": s.events_missed, "unnecessary": s.unnecessary_inspections, "cost_usd": s.total_cost})
st.dataframe(pd.DataFrame(tradeoff), use_container_width=True)
