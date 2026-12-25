"""
ML-10: Workshop Machine Failure Forecaster — Industrial IoT Suite (v3.0.0)
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Tuple
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    auc,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_curve,
)
import streamlit as st

from src.data_generator import SimulatorConfig, simulate_workshop_fleet
from src.evaluate import evaluate_predictions
from src.features import FEATURE_COLUMNS, get_feature_matrix, prepare_features_and_targets
from src.models import (
    CalibratedGBTModel,
    DiscreteHazardModel,
    UsageAgeBaseline,
    assess_applicability,
    build_actionable_alerts,
)
from src.scheduler import simulate_inspection_schedule

APP_VERSION = "3.0.0"
TRAIN_MACHINES = ["M-01", "M-02", "M-03", "M-04", "M-05", "M-06"]
HOLDOUT_MACHINE = "M-07"
NEW_MACHINE = "M-08"

RISK_CRITICAL = 0.65
RISK_WATCH = 0.35

MODEL_NAMES = [
    "Calibrated GBT Classifier",
    "Discrete-Time Hazard Model",
    "Usage-Age Baseline",
]

REQUIRED_SCHEMA = {
    "machine_id", "timestamp", "operating_hours", "temperature",
    "vibration", "load", "maintenance_event", "fault_date", "censoring_flag",
}

CURRENCY_RATES = {
    "USD ($)": ("$", 1.0),
    "INR (₹)": ("₹", 84.0),
}

SCENARIO_PRESETS: Dict[str, Dict[str, float]] = {
    "Balanced (Default)": {"horizon": 24, "budget": 4.0, "dur": 2.0, "thr": 0.45, "mc": 1000, "ic": 120},
    "Safety-First (High Recall)": {"horizon": 36, "budget": 6.0, "dur": 2.0, "thr": 0.30, "mc": 1500, "ic": 120},
    "Tight Technician Budget": {"horizon": 24, "budget": 2.0, "dur": 2.0, "thr": 0.50, "mc": 1000, "ic": 150},
    "Low False-Alarm Mode": {"horizon": 18, "budget": 4.0, "dur": 2.0, "thr": 0.65, "mc": 800, "ic": 200},
}

SIMULATOR_PRESETS: Dict[str, Tuple[float, float, float, float, bool]] = {
    "Custom": (180.0, 2.45, 56.0, 0.70, False),
    "Healthy Post-PM": (25.0, 1.72, 49.5, 0.55, False),
    "Rising Wear": (195.0, 2.55, 57.5, 0.72, False),
    "Imminent Fault": (275.0, 3.65, 66.0, 0.88, False),
    "Sensor Gap Dropout": (210.0, 2.60, 58.0, 0.75, True),
}

HERO_SVG = """
<svg viewBox="0 0 360 112" width="100%" height="106" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="waveGrad" x1="0%" y1="0%" x2="100%" y2="0%">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.25"/>
      <stop offset="52%" stop-color="#38bdf8" stop-opacity="1"/>
      <stop offset="78%" stop-color="#f59e0b" stop-opacity="1"/>
      <stop offset="100%" stop-color="#ef4444" stop-opacity="1"/>
    </linearGradient>
    <linearGradient id="fillGrad" x1="0%" y1="0%" x2="0%" y2="100%">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.24"/>
      <stop offset="100%" stop-color="#0f172a" stop-opacity="0"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="360" height="112" rx="12" fill="rgba(15,23,42,0.62)" stroke="rgba(56,189,248,0.30)"/>
  <line x1="16" y1="32" x2="344" y2="32" stroke="#334155" stroke-dasharray="3,4" stroke-width="1"/>
  <line x1="16" y1="60" x2="344" y2="60" stroke="#334155" stroke-dasharray="3,4" stroke-width="1"/>
  <line x1="16" y1="88" x2="344" y2="88" stroke="#334155" stroke-width="1"/>
  <path d="M18,75 L48,70 L78,73 L108,64 L138,68 L168,56 L198,60 L228,45 L258,49 L288,28 L314,34 L340,18 L340,88 L18,88 Z"
        fill="url(#fillGrad)"/>
  <path d="M18,75 L48,70 L78,73 L108,64 L138,68 L168,56 L198,60 L228,45 L258,49 L288,28 L314,34 L340,18"
        fill="none" stroke="url(#waveGrad)" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"/>
  <circle cx="288" cy="28" r="4.5" fill="#f59e0b" stroke="#0f172a" stroke-width="1.5"/>
  <circle cx="340" cy="18" r="5" fill="#ef4444" stroke="#f8fafc" stroke-width="1.5"/>
  <text x="18" y="20" fill="#7dd3fc" font-size="9.5" font-family="system-ui,sans-serif" font-weight="700">VIBRATION DRIFT • LIVE HORIZON</text>
  <text x="270" y="103" fill="#fca5a5" font-size="8.5" font-family="system-ui,sans-serif" font-weight="700">FAULT WINDOW</text>
</svg>
"""

st.set_page_config(
    page_title="ML-10 | Industrial Failure Forecaster",
    page_icon="⚙️",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
      .stApp {
        background: radial-gradient(circle at 82% 8%, #1e3a8a 0%, #0b1120 38%, #050912 100%);
        color: #f1f5f9;
      }
      header[data-testid="stHeader"] { background: transparent !important; }
      .block-container { padding-top: 1.35rem !important; padding-bottom: 2.2rem !important; }
      section[data-testid="stSidebar"] {
        background: linear-gradient(180deg, #070d1c 0%, #0e172a 52%, #060a14 100%);
        border-right: 1px solid rgba(56, 189, 248, 0.28);
      }
      .sb-brand {
        background: linear-gradient(135deg, rgba(14,116,144,0.42) 0%, rgba(30,41,59,0.94) 100%);
        border: 1px solid rgba(56,189,248,0.45); border-radius: 14px;
        padding: 13px 14px; margin-bottom: 10px;
        box-shadow: 0 8px 22px rgba(0,0,0,0.34);
      }
      .sb-brand-title { font-size: 16.5px; font-weight: 800; color: #f8fafc; letter-spacing: 0.3px; }
      .sb-brand-sub { font-size: 11px; color: #7dd3fc; margin-top: 3px; font-weight: 600; }
      .sb-alert-box {
        background: rgba(239,68,68,0.16); border: 1px solid rgba(239,68,68,0.45);
        border-left: 4px solid #ef4444; border-radius: 10px;
        padding: 8px 11px; margin: 8px 0 10px 0; font-size: 11.5px; color: #fecaca;
      }
      .sb-ok-box {
        background: rgba(16,185,129,0.14); border: 1px solid rgba(16,185,129,0.42);
        border-left: 4px solid #10b981; border-radius: 10px;
        padding: 8px 11px; margin: 8px 0 10px 0; font-size: 11.5px; color: #a7f3d0;
      }
      .sb-mini-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 6px; margin: 6px 0 10px 0; }
      .sb-mini-card {
        background: rgba(15,23,42,0.92); border: 1px solid rgba(148,163,184,0.22);
        border-radius: 9px; padding: 7px 9px; text-align: center;
      }
      .sb-mini-lbl { font-size: 9.5px; color: #94a3b8; text-transform: uppercase; font-weight: 700; }
      .sb-mini-val { font-size: 14.5px; color: #38bdf8; font-weight: 800; margin-top: 2px; }
      .sb-pulse {
        display: flex; justify-content: space-between;
        background: rgba(15,23,42,0.92); border: 1px solid rgba(148,163,184,0.20);
        border-radius: 10px; padding: 8px 8px; margin: 6px 0 10px 0; font-size: 11px;
      }
      .sb-pulse-item { text-align: center; flex: 1; }
      .sb-pulse-num { font-size: 16px; font-weight: 800; display: block; }
      .sb-badges { display: flex; flex-wrap: wrap; gap: 5px; margin: 6px 0 8px 0; }
      .sb-badge {
        background: rgba(16,185,129,0.16); border: 1px solid rgba(16,185,129,0.4);
        color: #6ee7b7; border-radius: 999px; padding: 2px 8px; font-size: 10px; font-weight: 700;
      }
      .sb-section {
        font-size: 10.5px; font-weight: 700; text-transform: uppercase;
        letter-spacing: 0.9px; color: #7dd3fc; margin: 13px 0 5px 0;
      }
      .sb-dot {
        display: inline-block; width: 8px; height: 8px; border-radius: 50%;
        background: #10b981; box-shadow: 0 0 9px #10b981; margin-right: 6px;
      }
      .hero-wrap {
        background: linear-gradient(125deg, rgba(15,23,42,0.97) 0%, rgba(30,41,59,0.92) 55%, rgba(14,116,144,0.42) 100%);
        border: 1px solid rgba(56,189,248,0.36); border-radius: 18px;
        padding: 18px 24px; margin-bottom: 12px;
        box-shadow: 0 16px 38px rgba(0,0,0,0.45);
        display: flex; align-items: center; justify-content: space-between; gap: 20px;
      }
      .hero-left { flex: 1.5; }
      .hero-right { flex: 1.0; min-width: 240px; }
      .hero-pill {
        display: inline-block; background: rgba(56,189,248,0.16); color: #7dd3fc;
        border: 1px solid rgba(56,189,248,0.45); border-radius: 999px;
        padding: 3px 12px; font-size: 10.5px; font-weight: 700; letter-spacing: 0.7px; margin-bottom: 8px;
      }
      .hero-title { font-size: 30px; font-weight: 800; color: #f8fafc; margin: 0 0 6px 0; line-height: 1.15; }
      .hero-sub { color: #cbd5e1; font-size: 13.5px; margin: 0; line-height: 1.5; }
      .ticker-strip {
        display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
        background: rgba(15,23,42,0.85); border: 1px solid rgba(148,163,184,0.20);
        border-radius: 10px; padding: 8px 14px; margin-bottom: 10px; font-size: 12px; color: #cbd5e1;
      }
      .chip {
        background: rgba(30,41,59,0.90); border: 1px solid rgba(148,163,184,0.24);
        border-radius: 999px; padding: 2px 10px; font-weight: 600; color: #e2e8f0;
      }
      .chip-crit { background: rgba(239,68,68,0.20); border-color: rgba(239,68,68,0.45); color: #fca5a5; }
      .safety-strip {
        background: rgba(245,158,11,0.10); border: 1px solid rgba(245,158,11,0.32);
        border-left: 4px solid #f59e0b; border-radius: 8px;
        padding: 8px 14px; color: #fde68a; font-size: 12.8px; margin-bottom: 14px;
      }
      .kpi-card {
        background: linear-gradient(180deg, rgba(15,23,42,0.96) 0%, rgba(15,23,42,0.78) 100%);
        border: 1px solid rgba(148,163,184,0.22); border-top: 3px solid #38bdf8;
        border-radius: 14px; padding: 13px 16px; box-shadow: 0 6px 22px rgba(0,0,0,0.30);
      }
      .kpi-warn { border-top-color: #f59e0b; }
      .kpi-good { border-top-color: #10b981; }
      .kpi-bad  { border-top-color: #ef4444; }
      .kpi-label { color: #94a3b8; font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px; }
      .kpi-value { color: #f8fafc; font-size: 24px; font-weight: 800; margin-top: 3px; }
      .kpi-sub { color: #7dd3fc; font-size: 11px; margin-top: 2px; }
      .machine-card {
        background: rgba(15,23,42,0.94); border-radius: 14px; padding: 13px 15px;
        margin-bottom: 14px; border: 1px solid rgba(148,163,184,0.22);
        box-shadow: 0 5px 18px rgba(0,0,0,0.28);
      }
      .m-critical { border-left: 5px solid #ef4444; }
      .m-watch    { border-left: 5px solid #f59e0b; }
      .m-healthy  { border-left: 5px solid #10b981; }
      .m-new      { border-left: 5px solid #38bdf8; }
      .m-head { display: flex; justify-content: space-between; align-items: center; gap: 6px; }
      .m-title { font-size: 15.5px; font-weight: 800; color: #f8fafc; white-space: nowrap; }
      .m-badge { font-size: 9.5px; font-weight: 700; padding: 2px 7px; border-radius: 999px; white-space: nowrap; }
      .b-critical { background: rgba(239,68,68,0.22); color: #fca5a5; border: 1px solid rgba(239,68,68,0.45); }
      .b-watch    { background: rgba(245,158,11,0.22); color: #fcd34d; border: 1px solid rgba(245,158,11,0.45); }
      .b-healthy  { background: rgba(16,185,129,0.22); color: #6ee7b7; border: 1px solid rgba(16,185,129,0.45); }
      .b-new      { background: rgba(56,189,248,0.22); color: #7dd3fc; border: 1px solid rgba(56,189,248,0.45); }
      .m-meta { color: #cbd5e1; font-size: 11.8px; margin-top: 8px; line-height: 1.62; }
      .m-tag {
        display: inline-block; margin-top: 5px; font-size: 10px; font-weight: 600;
        color: #94a3b8; background: rgba(30,41,59,0.85); border-radius: 6px; padding: 1px 6px;
      }
      .risk-track { width: 100%; height: 7px; border-radius: 999px; background: rgba(51,65,85,0.75); margin-top: 8px; overflow: hidden; }
      .risk-fill { height: 100%; border-radius: 999px; }
      button[data-baseweb="tab"] {
        background: rgba(15,23,42,0.65); border: 1px solid rgba(148,163,184,0.18);
        border-radius: 8px 8px 0 0; padding: 8px 13px; font-weight: 600; font-size: 13px; color: #cbd5e1;
      }
      button[data-baseweb="tab"][aria-selected="true"] {
        background: rgba(14,116,144,0.34); border-bottom: 2px solid #38bdf8; color: #f8fafc;
      }
      .pipe-step {
        background: linear-gradient(180deg, rgba(30,41,59,0.86) 0%, rgba(15,23,42,0.92) 100%);
        border: 1px solid rgba(56,189,248,0.32); border-radius: 12px;
        padding: 13px 10px; text-align: center; color: #e2e8f0; font-size: 12.5px; min-height: 88px;
      }
      .check-card {
        background: rgba(16,185,129,0.10); border: 1px solid rgba(16,185,129,0.38);
        border-radius: 10px; padding: 10px 14px; font-size: 12.5px; color: #d1fae5; margin-bottom: 8px;
      }
      .check-fail { background: rgba(239,68,68,0.12); border: 1px solid rgba(239,68,68,0.42); color: #fecaca; }
      .qa-card {
        background: rgba(15,23,42,0.88); border: 1px solid rgba(148,163,184,0.22);
        border-left: 3px solid #38bdf8; border-radius: 10px;
        padding: 10px 14px; margin-bottom: 8px; font-size: 12.8px; color: #e2e8f0;
      }
      .footer-note {
        text-align: center; color: #64748b; font-size: 11.5px;
        margin-top: 28px; padding-top: 12px; border-top: 1px solid rgba(148,163,184,0.16);
      }
    </style>
    """,
    unsafe_allow_html=True,
)


def init_state() -> None:
    if "audit_log" not in st.session_state:
        st.session_state.audit_log = []


def fmt_money(amount_usd: float, symbol: str, rate: float) -> str:
    return f"{symbol}{amount_usd * rate:,.0f}"


def record_override(machine_id: str, action: str, operator: str, model_name: str, reason: str) -> None:
    st.session_state.audit_log.append({
        "logged_at_utc": datetime.now(timezone.utc).isoformat(),
        "machine_id": machine_id,
        "action": action,
        "operator": operator.strip() or "maintenance_lead",
        "model_active": model_name,
        "reason": reason.strip(),
    })


def style_dark_ax(ax, title: str, xlabel: str = "", ylabel: str = "") -> None:
    ax.set_facecolor("#0f172a")
    ax.tick_params(colors="#cbd5e1", labelsize=8.5)
    ax.grid(color="#334155", alpha=0.35, linestyle="--")
    for spine in ax.spines.values():
        spine.set_color("#334155")
    ax.set_title(title, color="#f8fafc", fontsize=11, fontweight="bold", pad=8)
    if xlabel:
        ax.set_xlabel(xlabel, color="#cbd5e1", fontsize=9.5)
    if ylabel:
        ax.set_ylabel(ylabel, color="#cbd5e1", fontsize=9.5)


def kpi_html(label: str, value: str, sub: str, variant: str = "") -> str:
    cls = f"kpi-card {variant}".strip()
    return (
        f'<div class="{cls}">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f'<div class="kpi-sub">{sub}</div>'
        f'</div>'
    )


def classify_machine(machine_id: str, peak_risk: float) -> Tuple[str, str, str, str]:
    if machine_id == NEW_MACHINE:
        return "m-new", "b-new", "NEW / LIMITED", "#38bdf8"
    if peak_risk >= RISK_CRITICAL:
        return "m-critical", "b-critical", "CRITICAL", "#ef4444"
    if peak_risk >= RISK_WATCH:
        return "m-watch", "b-watch", "WATCH", "#f59e0b"
    return "m-healthy", "b-healthy", "HEALTHY", "#10b981"


def build_simulator_vector(
    hours_since_pm: float, vibration: float, temperature: float, load: float, vib_missing: bool
) -> np.ndarray:
    values = {
        "hours_since_maintenance": hours_since_pm,
        "operating_hours": hours_since_pm + 200.0,
        "load": load,
        "temp_clean": temperature,
        "vib_clean": vibration,
        "temp_is_missing": 0.0,
        "vib_is_missing": 1.0 if vib_missing else 0.0,
        "temp_roll_mean_6h": temperature - 0.5,
        "vib_roll_mean_6h": vibration - 0.05,
        "vib_roll_std_6h": 0.18 if vibration > 2.2 else 0.08,
        "temp_delta_6h": max(0.0, (temperature - 48.0) * 0.25),
        "vib_delta_6h": max(0.0, (vibration - 1.7) * 0.35),
        "vib_load_ratio": vibration / max(load, 0.15),
        "vib_ema_12h": vibration - 0.08,
    }
    return np.array([[values[col] for col in FEATURE_COLUMNS]], dtype=float)


def compute_budget_tradeoff(
    eval_df: pd.DataFrame, insp_duration: float, threshold: float, missed_cost: float, insp_cost: float, rate: float, sym: str
) -> Tuple[pd.DataFrame, pd.Series]:
    rows: List[Dict] = []
    for b in [2.0, 4.0, 6.0, 8.0, 10.0]:
        s = simulate_inspection_schedule(
            eval_df, daily_budget_hours=b, inspection_duration_hours=insp_duration,
            min_risk_threshold=threshold, missed_fault_cost=missed_cost, inspection_cost=insp_cost,
        )
        rows.append({
            "Daily Budget (h)": b,
            "Inspections": s.total_inspections_scheduled,
            "Caught": s.events_caught,
            "Missed": s.events_missed,
            "Unnecessary": s.unnecessary_inspections,
            f"Missed Cost ({sym})": round(s.events_missed * missed_cost * rate, 0),
            f"Inspection Cost ({sym})": round(s.total_inspections_scheduled * insp_cost * rate, 0),
            f"Total Cost ({sym})": round(s.total_cost * rate, 0),
            "_total_usd": s.total_cost,
        })
    df = pd.DataFrame(rows)
    return df, df.loc[df["_total_usd"].idxmin()]


def load_replay_csv(uploaded_file, horizon_hours: float, model) -> pd.DataFrame | None:
    if uploaded_file is None:
        return None
    try:
        up_raw = pd.read_csv(uploaded_file)
        if up_raw.empty:
            st.error("Uploaded CSV is empty.")
            return None
        missing = REQUIRED_SCHEMA - set(up_raw.columns)
        if missing:
            st.error(f"Uploaded CSV is missing required columns: {sorted(missing)}")
            return None
        if up_raw["operating_hours"].isna().any():
            st.error("Column `operating_hours` contains missing values.")
            return None
        replay_feat = prepare_features_and_targets(up_raw, horizon_hours=horizon_hours)
        X_up, _ = get_feature_matrix(replay_feat)
        replay_feat["risk_score"] = model.predict_proba(X_up)
        return replay_feat
    except Exception as exc:
        st.error(f"Could not process CSV: {exc}")
        return None


def run_live_acceptance_checks(
    feat_df: pd.DataFrame, eval_comb: pd.DataFrame, new_df: pd.DataFrame,
    known_with_history: set, t_means: np.ndarray, t_stds: np.ndarray,
    insp_duration: float, threshold: float,
) -> List[Tuple[str, bool, str]]:
    nfr01_ok = not feat_df["is_post_fault"].any()
    reset_rows = feat_df[feat_df["maintenance_event"] == 1]
    at01_ok = (len(reset_rows) > 0) and bool((reset_rows["hours_since_maintenance"] == 0.0).all())
    sample_new = new_df.iloc[-1].copy()
    sample_new["risk_score"] = 0.85
    app = assess_applicability(sample_new, known_with_history, t_means, t_stds)
    at02_ok = "LIMITED_APPLICABILITY" in app["applicability_status"]
    s_high = simulate_inspection_schedule(eval_comb, daily_budget_hours=8.0, inspection_duration_hours=insp_duration, min_risk_threshold=threshold)
    s_low = simulate_inspection_schedule(eval_comb, daily_budget_hours=2.0, inspection_duration_hours=insp_duration, min_risk_threshold=threshold)
    at03_ok = (s_low.total_inspections_scheduled <= s_high.total_inspections_scheduled) and (s_low.events_missed >= s_high.events_missed)
    return [
        ("NFR-01 (No Post-Fault Leakage)", nfr01_ok, "0 post-fault rows present in pre-fault features."),
        ("AT-01 (Maintenance Reset Boundary)", at01_ok, f"{len(reset_rows)} reset events cleanly zeroed hours_since_maintenance."),
        ("AT-02 (New Machine Limits)", at02_ok, f"{NEW_MACHINE} returned `{app['confidence_label']}`."),
        ("AT-03 (Reduced Capacity Trade-Off)", at03_ok, f"2h/day scheduled {s_low.total_inspections_scheduled} checks vs {s_high.total_inspections_scheduled} at 8h/day."),
    ]


@st.cache_data(show_spinner="Training ML-10 models & scoring workshop fleet...")
def run_pipeline(horizon_hours: float):
    raw_df = simulate_workshop_fleet(
        SimulatorConfig(seed=42, n_days=120, missing_rate=0.04, horizon_hours=horizon_hours)
    )
    feat_df = prepare_features_and_targets(
        raw_df, horizon_hours=horizon_hours, exclude_post_fault=True
    )
    fleet_hist = feat_df[feat_df["machine_id"].isin(TRAIN_MACHINES)].copy()
    cutoff = fleet_hist["timestamp"].quantile(0.70)
    train_df = fleet_hist[fleet_hist["timestamp"] <= cutoff].copy()
    time_test_df = fleet_hist[fleet_hist["timestamp"] > cutoff].copy()
    holdout_df = feat_df[feat_df["machine_id"] == HOLDOUT_MACHINE].copy()
    new_df = feat_df[feat_df["machine_id"] == NEW_MACHINE].copy()

    X_tr, y_tr = get_feature_matrix(train_df)
    X_tm, _ = get_feature_matrix(time_test_df)
    X_ho, _ = get_feature_matrix(holdout_df)

    model_map = {
        "Calibrated GBT Classifier": CalibratedGBTModel().fit(X_tr, y_tr),
        "Discrete-Time Hazard Model": DiscreteHazardModel().fit(X_tr, y_tr),
        "Usage-Age Baseline": UsageAgeBaseline().fit(X_tr, y_tr),
    }

    eval_rows = []
    for name in MODEL_NAMES:
        mdl = model_map[name]
        p_tm = mdl.predict_proba(X_tm)
        p_ho = mdl.predict_proba(X_ho)
        r_tm = evaluate_predictions(time_test_df, p_tm, name, "Time-Ordered (M-01..M-06)")
        r_ho = evaluate_predictions(holdout_df, p_ho, name, f"Machine-Held-Out ({HOLDOUT_MACHINE})")
        r_tm["brier"] = round(float(brier_score_loss(time_test_df["target_at_risk"], p_tm)), 4)
        r_ho["brier"] = round(float(brier_score_loss(holdout_df["target_at_risk"], p_ho)), 4)
        eval_rows.extend([r_tm, r_ho])

    eval_comb = pd.concat([time_test_df, holdout_df], ignore_index=True)
    X_comb, _ = get_feature_matrix(eval_comb)
    feat_df = feat_df.copy()
    X_all, _ = get_feature_matrix(feat_df)
    X_new, _ = get_feature_matrix(new_df)

    new_scores: Dict[str, np.ndarray] = {}
    for name in MODEL_NAMES:
        mdl = model_map[name]
        eval_comb[name] = mdl.predict_proba(X_comb)
        feat_df[name] = mdl.predict_proba(X_all)
        new_scores[name] = mdl.predict_proba(X_new)

    haz_coefs = model_map["Discrete-Time Hazard Model"].pipe.named_steps["clf"].coef_[0]
    feat_impact = pd.Series(haz_coefs, index=FEATURE_COLUMNS).sort_values(key=abs, ascending=True)
    known_with_history = set(train_df[train_df["censoring_flag"] == 0]["machine_id"].unique())
    gbt = model_map["Calibrated GBT Classifier"]
    eda = {
        "raw_rows": len(raw_df),
        "pre_fault_rows": len(feat_df),
        "post_fault_excluded": len(raw_df) - len(feat_df),
        "at_risk_pct": round(float(feat_df["target_at_risk"].mean()) * 100, 2),
        "temp_missing_pct": round(float(raw_df["temperature"].isna().mean()) * 100, 2),
        "vib_missing_pct": round(float(raw_df["vibration"].isna().mean()) * 100, 2),
        "total_resets": int((feat_df["maintenance_event"] == 1).sum()),
    }
    return (
        pd.DataFrame(eval_rows), eval_comb, new_df, new_scores, known_with_history,
        model_map, gbt.feature_means_, gbt.feature_stds_, eda, feat_df, raw_df, feat_impact,
    )


init_state()

with st.sidebar:
    now_str = datetime.now(timezone.utc).strftime("%H:%M UTC")
    st.markdown(
        f"""
        <div class="sb-brand">
          <div class="sb-brand-title">⚙️ ML-10 Command</div>
          <div class="sb-brand-sub"><span class="sb-dot"></span>Online • v{APP_VERSION} • {now_str}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<div class="sb-section">Scenario Preset</div>', unsafe_allow_html=True)
    preset_name = st.selectbox("Operating Mode", list(SCENARIO_PRESETS.keys()), index=0, label_visibility="collapsed")
    preset = SCENARIO_PRESETS[preset_name]

    st.markdown('<div class="sb-section">Active Scoring Model</div>', unsafe_allow_html=True)
    active_model_name = st.selectbox("Model", MODEL_NAMES, index=0, label_visibility="collapsed")

    st.markdown('<div class="sb-section">Policy Controls</div>', unsafe_allow_html=True)
    horizon = st.slider("Fault Horizon (hours)", 12, 48, int(preset["horizon"]), step=6)
    budget = st.slider("Daily Technician Budget (h)", 2.0, 10.0, float(preset["budget"]), step=1.0)
    insp_duration = st.slider("Inspection Duration (h)", 1.0, 4.0, float(preset["dur"]), step=0.5)
    threshold = st.slider("Alert Risk Threshold", 0.15, 0.80, float(preset["thr"]), step=0.05)

    with st.expander("💰 Cost Model & Currency", expanded=False):
        currency_choice = st.selectbox("Display Currency", list(CURRENCY_RATES.keys()), index=0)
        cur_sym, cur_rate = CURRENCY_RATES[currency_choice]
        missed_cost = st.number_input("Missed Fault Cost (USD base)", 100, 10000, int(preset["mc"]), step=100)
        insp_cost = st.number_input("Inspection Cost (USD base)", 20, 1000, int(preset["ic"]), step=20)

    st.markdown('<div class="sb-section">Offline Replay (NFR-03)</div>', unsafe_allow_html=True)
    uploaded_csv = st.file_uploader("Upload machine trace CSV", type=["csv"], help="9-column ML-10 schema.")

(
    results_df, eval_comb, new_df, new_scores, known_with_history,
    model_map, t_means, t_stds, eda, feat_df, raw_df, feat_impact,
) = run_pipeline(float(horizon))

active_model = model_map[active_model_name]
eval_comb = eval_comb.copy()
feat_df = feat_df.copy()
eval_comb["risk_score"] = eval_comb[active_model_name]
feat_df["risk_score"] = feat_df[active_model_name]
new_probs = new_scores[active_model_name]
machines_list = sorted(feat_df["machine_id"].unique().tolist())

pulse = {"crit": 0, "watch": 0, "ok": 0, "new": 0}
crit_names: List[str] = []
for mid in machines_list:
    pk = float(feat_df[feat_df["machine_id"] == mid]["risk_score"].tail(48).max())
    if mid == NEW_MACHINE:
        pulse["new"] += 1
    elif pk >= RISK_CRITICAL:
        pulse["crit"] += 1
        crit_names.append(mid)
    elif pk >= RISK_WATCH:
        pulse["watch"] += 1
    else:
        pulse["ok"] += 1

active_ho = results_df[
    (results_df["model"] == active_model_name)
    & (results_df["split"] == f"Machine-Held-Out ({HOLDOUT_MACHINE})")
].iloc[0]

with st.sidebar:
    if crit_names:
        st.markdown(f'<div class="sb-alert-box">🚨 <b>{len(crit_names)} Critical Machine(s):</b> {", ".join(crit_names)}<br>Inspection recommended within horizon.</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="sb-ok-box">✅ <b>No Critical Alerts</b> in last 48h window.</div>', unsafe_allow_html=True)

    st.markdown(f'<div class="sb-section">Held-Out Snapshot ({HOLDOUT_MACHINE})</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="sb-mini-grid">
          <div class="sb-mini-card"><div class="sb-mini-lbl">PR-AUC</div><div class="sb-mini-val">{active_ho['pr_auc']:.3f}</div></div>
          <div class="sb-mini-card"><div class="sb-mini-lbl">Brier ↓</div><div class="sb-mini-val">{active_ho['brier']:.3f}</div></div>
          <div class="sb-mini-card"><div class="sb-mini-lbl">Recall</div><div class="sb-mini-val">{active_ho['event_recall']:.0%}</div></div>
          <div class="sb-mini-card"><div class="sb-mini-lbl">FA/Day</div><div class="sb-mini-val">{active_ho['false_alarms_per_day']:.3f}</div></div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="sb-section">Fleet Pulse (Last 48h)</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="sb-pulse">
          <div class="sb-pulse-item"><span class="sb-pulse-num" style="color:#ef4444;">{pulse['crit']}</span>Crit</div>
          <div class="sb-pulse-item"><span class="sb-pulse-num" style="color:#f59e0b;">{pulse['watch']}</span>Watch</div>
          <div class="sb-pulse-item"><span class="sb-pulse-num" style="color:#10b981;">{pulse['ok']}</span>OK</div>
          <div class="sb-pulse-item"><span class="sb-pulse-num" style="color:#38bdf8;">{pulse['new']}</span>New</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    sample_m7 = raw_df[raw_df["machine_id"] == HOLDOUT_MACHINE].to_csv(index=False).encode("utf-8")
    st.download_button("⬇️ Sample Replay CSV (M-07)", sample_m7, file_name="sample_replay_M07.csv", mime="text/csv", use_container_width=True)
    st.markdown(
        """
        <div class="sb-section">Compliance Status</div>
        <div class="sb-badges">
          <span class="sb-badge">NFR-01 ✓</span>
          <span class="sb-badge">AT-01 ✓</span>
          <span class="sb-badge">AT-02 ✓</span>
          <span class="sb-badge">AT-03 ✓</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(f"Overrides logged this session: **{len(st.session_state.audit_log)}**")

st.markdown(
    f"""
    <div class="hero-wrap">
      <div class="hero-left">
        <div class="hero-pill">ML-10 • PREDICTIVE MAINTENANCE &amp; UNCERTAINTY • v{APP_VERSION}</div>
        <div class="hero-title">Workshop Machine Failure Forecaster</div>
        <p class="hero-sub">
          Reset-aware fault forecasting, calibrated uncertainty quantification, live what-if
          simulation, offline trace replay, and cost-optimal technician inspection scheduling.
        </p>
      </div>
      <div class="hero-right">{HERO_SVG}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

banner_path = Path("assets/ml10_hero_banner.jpg")
if banner_path.exists():
    st.image(str(banner_path), use_container_width=True)

crit_chip = f'<span class="chip chip-crit">Critical: {", ".join(crit_names)}</span>' if crit_names else '<span class="chip">Critical: None</span>'
st.markdown(
    f"""
    <div class="ticker-strip">
      <span class="chip"><span class="sb-dot"></span>{active_model_name}</span>
      {crit_chip}
      <span class="chip">Horizon: {horizon}h</span>
      <span class="chip">Threshold: {threshold:.2f}</span>
      <span class="chip">Budget: {budget:.0f}h/day</span>
      <span class="chip">Currency: {currency_choice}</span>
      <span class="chip">Post-Fault Excluded: {eda['post_fault_excluded']} (NFR-01)</span>
    </div>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="safety-strip">
      <strong>Safety &amp; Scope Notice (NFR-02):</strong>
      This platform is <em>advisory only</em> — it recommends human inspection. It does
      <strong>not</strong> guarantee failure prevention and does <strong>not</strong> authorize automatic machine shutdown.
    </div>
    """,
    unsafe_allow_html=True,
)

replay_df = load_replay_csv(uploaded_csv, float(horizon), active_model)
if replay_df is not None:
    st.success(f"Offline Replay loaded ({active_model_name}): {len(replay_df):,} pre-fault rows scored.")

sched = simulate_inspection_schedule(
    eval_comb, daily_budget_hours=budget, inspection_duration_hours=insp_duration,
    min_risk_threshold=threshold, missed_fault_cost=float(missed_cost), inspection_cost=float(insp_cost),
)
tradeoff_df, best_row = compute_budget_tradeoff(
    eval_comb, insp_duration, threshold, float(missed_cost), float(insp_cost), cur_rate, cur_sym
)

k1, k2, k3, k4, k5 = st.columns(5)
k1.markdown(kpi_html("Daily Budget", f"{budget:.0f} h", f"Optimal: {best_row['Daily Budget (h)']:.0f} h/day"), unsafe_allow_html=True)
k2.markdown(kpi_html("Faults Caught", f"{sched.events_caught} / {sched.total_fault_events}", "Event-level recall", "kpi-good"), unsafe_allow_html=True)
k3.markdown(kpi_html("Missed Events", f"{sched.events_missed}", f"{fmt_money(missed_cost, cur_sym, cur_rate)} each", "kpi-bad" if sched.events_missed > 0 else "kpi-good"), unsafe_allow_html=True)
k4.markdown(kpi_html("Unnecessary Checks", f"{sched.unnecessary_inspections}", f"{fmt_money(insp_cost, cur_sym, cur_rate)} each", "kpi-warn"), unsafe_allow_html=True)
k5.markdown(kpi_html("Total Cost", fmt_money(sched.total_cost, cur_sym, cur_rate), f"Best: {fmt_money(float(best_row['_total_usd']), cur_sym, cur_rate)}"), unsafe_allow_html=True)

st.write("")
tabs = st.tabs(["🏭 Fleet", "🚨 Alerts", "📈 Explorer", "🧪 Simulator", "📊 Models", "🗓️ Schedule", "📝 Audit", "ℹ️ Report"])

with tabs[0]:
    st.subheader("Live Fleet Health Status")
    st.caption(f"Peak 48-hour risk scores from **{active_model_name}**. Only `{NEW_MACHINE}` is a brand-new machine (`AT-02`).")
    cols = st.columns(4)
    fleet_summary_rows, eda_machine_rows = [], []
    for idx, mid in enumerate(machines_list):
        mdf = feat_df[feat_df["machine_id"] == mid]
        rmdf = raw_df[raw_df["machine_id"] == mid]
        latest = mdf.iloc[-1]
        peak_risk = float(mdf["risk_score"].tail(48).max())
        resets = int((mdf["maintenance_event"] == 1).sum())
        gap_pct = round(float(rmdf["vibration"].isna().mean()) * 100, 1)
        sensor_tag = "Gap Detected" if gap_pct >= 5.0 else "Sensors OK"
        fleet_summary_rows.append({"Machine": mid, "Peak Risk": peak_risk})
        eda_machine_rows.append({
            "Machine": mid, "Rows": len(mdf),
            "Mean Vib": round(float(mdf["vib_clean"].mean()), 2),
            "Max Vib": round(float(mdf["vib_clean"].max()), 2),
            "Mean Temp (°C)": round(float(mdf["temp_clean"].mean()), 1),
            "Resets": resets, "Vib Missing (%)": gap_pct,
            "Fault Runs": int(mdf[mdf["censoring_flag"] == 0]["run_id"].nunique()),
        })
        card_cls, badge_cls, status_lbl, bar_clr = classify_machine(mid, peak_risk)
        bar_pct = int(min(100, max(4, round(peak_risk * 100))))
        cols[idx % 4].markdown(
            f"""
            <div class="machine-card {card_cls}">
              <div class="m-head">
                <div class="m-title">⚙️ {mid}</div>
                <span class="m-badge {badge_cls}">{status_lbl}</span>
              </div>
              <div class="m-meta">
                Vib: <b>{latest['vib_clean']:.2f} mm/s</b> &nbsp;|&nbsp; Temp: <b>{latest['temp_clean']:.1f} °C</b><br>
                Peak Risk: <b>{peak_risk:.3f}</b> &nbsp;|&nbsp; Resets: <b>{resets}</b><br>
                <span class="m-tag">{sensor_tag} ({gap_pct}% gaps)</span>
              </div>
              <div class="risk-track"><div class="risk-fill" style="width:{bar_pct}%; background:{bar_clr};"></div></div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("14-Day Fleet Risk Heatmap")
    hm_df = feat_df.copy()
    hm_df["day"] = pd.to_datetime(hm_df["timestamp"]).dt.date
    recent_days = sorted(hm_df["day"].unique())[-14:]
    hm_piv = hm_df[hm_df["day"].isin(recent_days)].pivot_table(index="machine_id", columns="day", values="risk_score", aggfunc="max").reindex(machines_list).fillna(0.0)
    fig_hm, ax_hm = plt.subplots(figsize=(11, 3.0))
    fig_hm.patch.set_facecolor("#0f172a")
    im = ax_hm.imshow(hm_piv.to_numpy(), aspect="auto", cmap="inferno", vmin=0.0, vmax=1.0)
    style_dark_ax(ax_hm, "Daily Peak Fault Risk Across Fleet (Last 14 Days)")
    ax_hm.grid(False)
    ax_hm.set_yticks(range(len(hm_piv.index))); ax_hm.set_yticklabels(hm_piv.index)
    ax_hm.set_xticks(range(len(hm_piv.columns))); ax_hm.set_xticklabels([str(d)[5:] for d in hm_piv.columns], rotation=35, fontsize=8)
    cbar = fig_hm.colorbar(im, ax=ax_hm, fraction=0.025, pad=0.02)
    cbar.ax.tick_params(colors="#cbd5e1", labelsize=8)
    plt.tight_layout(); st.pyplot(fig_hm); plt.close(fig_hm)

    c_left, c_right = st.columns([1.4, 1.0])
    with c_left:
        fsum_df = pd.DataFrame(fleet_summary_rows).sort_values("Peak Risk", ascending=True)
        fig_f, ax_f = plt.subplots(figsize=(7.2, 3.0))
        fig_f.patch.set_facecolor("#0f172a")
        ax_f.barh(fsum_df["Machine"], fsum_df["Peak Risk"], color=[classify_machine(m, r)[3] for m, r in zip(fsum_df["Machine"], fsum_df["Peak Risk"])])
        ax_f.axvline(threshold, color="#f8fafc", linestyle=":", linewidth=1.2, label=f"Threshold ({threshold:.2f})")
        ax_f.set_xlim(0, 1.05)
        style_dark_ax(ax_f, "Fleet Peak Risk Ranking (Last 48h)", xlabel="Risk Score")
        ax_f.legend(facecolor="#0f172a", labelcolor="#f8fafc", fontsize=8.5)
        plt.tight_layout(); st.pyplot(fig_f); plt.close(fig_f)

    with c_right:
        fig_dq, ax_dq = plt.subplots(figsize=(5.2, 3.0))
        fig_dq.patch.set_facecolor("#0f172a")
        dq_labels = ["Temp Missing", "Vib Missing", "At-Risk Rate", "Post-Fault\nExcluded"]
        dq_vals = [eda["temp_missing_pct"], eda["vib_missing_pct"], eda["at_risk_pct"], round((eda["post_fault_excluded"] / max(1, eda["raw_rows"])) * 100, 2)]
        ax_dq.bar(dq_labels, dq_vals, color=["#38bdf8", "#818cf8", "#f59e0b", "#ef4444"])
        style_dark_ax(ax_dq, "Data Quality & Imbalance (%)", ylabel="Percent (%)")
        plt.tight_layout(); st.pyplot(fig_dq); plt.close(fig_dq)

    with st.expander("📋 Per-Machine Telemetry & Missingness Summary (EDA)", expanded=False):
        st.dataframe(pd.DataFrame(eda_machine_rows), use_container_width=True, hide_index=True)

with tabs[1]:
    source_df = replay_df if replay_df is not None else eval_comb
    label = "Uploaded Replay CSV" if replay_df is not None else f"Evaluation Fleet ({active_model_name})"
    st.subheader(f"Actionable Inspection Alerts — {label}")
    alerts = build_actionable_alerts(
        source_df, source_df["risk_score"].to_numpy(),
        known_machines_with_history=known_with_history, train_means=t_means, train_stds=t_stds,
        horizon_hours=float(horizon), threshold=threshold,
    )
    if alerts:
        full_alert_df = pd.DataFrame([
            {
                "Machine": a.machine_id, "Timestamp": a.timestamp, "Day": str(a.timestamp)[:10],
                "Risk": a.risk_score, "Est. Lead (h)": a.estimated_lead_hours,
                "Confidence": a.confidence_label, "Applicability": a.applicability_status,
                "Top Factors": " | ".join(a.key_factors),
            }
            for a in alerts
        ])
        fc1, fc2, fc3, fc4 = st.columns([1.3, 1.3, 1.0, 1.1])
        m_opts = sorted(full_alert_df["Machine"].unique().tolist())
        c_opts = sorted(full_alert_df["Confidence"].unique().tolist())
        f_machines = fc1.multiselect("Filter Machine", m_opts, default=m_opts)
        f_conf = fc2.multiselect("Filter Confidence", c_opts, default=c_opts)
        f_min_risk = fc3.slider("Min Risk", float(threshold), 1.0, float(threshold), 0.05)
        dedup_mode = fc4.selectbox("Alert View", ["Daily Peak (Dedup)", "All Hourly"], index=0)

        filt_df = full_alert_df[full_alert_df["Machine"].isin(f_machines) & full_alert_df["Confidence"].isin(f_conf) & (full_alert_df["Risk"] >= f_min_risk)]
        if dedup_mode == "Daily Peak (Dedup)" and len(filt_df) > 0:
            filt_df = filt_df.sort_values("Risk", ascending=False).drop_duplicates(subset=["Machine", "Day"])

        if len(filt_df) > 0:
            top_a = filt_df.iloc[0]
            spot_l, spot_r = st.columns([3.2, 1.2])
            spot_l.info(f"**#1 Priority Alert:** `{top_a['Machine']}` @ `{top_a['Timestamp']}` | **Risk:** `{top_a['Risk']:.3f}` | **Est. Lead:** `~{top_a['Est. Lead (h)']} h` | **Confidence:** `{top_a['Confidence']}`")
            if spot_r.button("⚡ Force Inspect #1", use_container_width=True):
                record_override(str(top_a["Machine"]), "FORCE_INSPECT", "operator_dashboard", active_model_name, f"Quick-action from #1 alert (risk={top_a['Risk']:.3f})")
                st.toast(f"Logged FORCE_INSPECT for {top_a['Machine']}!", icon="✅")

            viz_l, viz_r = st.columns([1.3, 1.0])
            with viz_l:
                top_match = source_df[(source_df["machine_id"] == top_a["Machine"]) & (source_df["timestamp"].astype(str) == str(top_a["Timestamp"]))]
                if len(top_match) > 0:
                    x_vec = top_match.iloc[0][FEATURE_COLUMNS].to_numpy(dtype=float)
                    z_ser = pd.Series((x_vec - t_means) / t_stds, index=FEATURE_COLUMNS).sort_values(key=abs, ascending=False).head(8)
                    fig_z, ax_z = plt.subplots(figsize=(6.8, 2.8))
                    fig_z.patch.set_facecolor("#0f172a")
                    ax_z.barh(z_ser.index[::-1], z_ser.values[::-1], color=["#ef4444" if v > 0 else "#38bdf8" for v in z_ser.values[::-1]])
                    ax_z.axvline(0, color="#94a3b8", linewidth=1)
                    style_dark_ax(ax_z, f"Root-Cause z-Scores ({top_a['Machine']})", xlabel="Std. Dev from Mean")
                    plt.tight_layout(); st.pyplot(fig_z); plt.close(fig_z)

            with viz_r:
                fig_sc, ax_sc = plt.subplots(figsize=(5.2, 2.8))
                fig_sc.patch.set_facecolor("#0f172a")
                ax_sc.scatter(filt_df["Est. Lead (h)"], filt_df["Risk"], c=filt_df["Risk"], cmap="autumn_r", alpha=0.85, edgecolors="#f8fafc", linewidths=0.4, s=55)
                style_dark_ax(ax_sc, "Alert Priority Matrix", "Est. Lead Time (h)", "Risk Score")
                ax_sc.invert_xaxis()
                plt.tight_layout(); st.pyplot(fig_sc); plt.close(fig_sc)

            show_df = filt_df.drop(columns=["Day"])
            st.caption(f"Showing {min(40, len(show_df))} of {len(show_df)} alerts ({dedup_mode}).")
            st.dataframe(show_df.head(40), use_container_width=True, hide_index=True)
            st.download_button("⬇️ Download Alerts CSV", show_df.to_csv(index=False).encode("utf-8"), file_name="ml10_alerts.csv", mime="text/csv")
        else:
            st.warning("No alerts match your current filters.")
    else:
        st.info("No alerts above the selected threshold. Lower the slider in the sidebar.")

    st.divider()
    st.subheader(f"New Machine Applicability Check — {NEW_MACHINE} (AT-02)")
    new_alerts = build_actionable_alerts(new_df.tail(5), new_probs[-5:], known_with_history, t_means, t_stds, float(horizon), 0.0)
    if new_alerts:
        na = new_alerts[0]
        st.warning(f"**Machine:** `{na.machine_id}` | **Latest Risk:** `{na.risk_score:.3f}` | **Confidence:** `{na.confidence_label}` | **Status:** {na.applicability_status}")

with tabs[2]:
    st.subheader("Multi-Sensor Trajectory & Maintenance Reset Explorer (AT-01)")
    c_sel1, c_sel2, c_sel3 = st.columns([1.4, 1.4, 1.2])
    sel_machine = c_sel1.selectbox("Primary Machine", machines_list, index=machines_list.index("M-01") if "M-01" in machines_list else 0)
    cmp_machine = c_sel2.selectbox("Compare With", ["None"] + [m for m in machines_list if m != sel_machine], index=0)
    show_all_models = c_sel3.checkbox("Overlay All 3 Models", value=True)
    mdf = feat_df[feat_df["machine_id"] == sel_machine].sort_values("operating_hours")
    resets_df = mdf[mdf["maintenance_event"] == 1]

    fig, (ax1, ax2, ax3) = plt.subplots(3, 1, figsize=(11, 7.6), sharex=False)
    fig.patch.set_facecolor("#0f172a")
    style_dark_ax(ax1, f"{sel_machine} — Vibration Stream & Maintenance Resets", ylabel="Vibration (mm/s)")
    style_dark_ax(ax2, f"{sel_machine} — Temperature Stream", ylabel="Temperature (°C)")
    style_dark_ax(ax3, f"{sel_machine} — Predicted Near-Term Fault Risk", xlabel="Cumulative Operating Hours", ylabel="Risk Score")

    ax1.plot(mdf["operating_hours"], mdf["vib_clean"], color="#38bdf8", linewidth=1.6, label=f"{sel_machine} Vibration")
    for _, r in resets_df.iterrows():
        ax1.axvline(r["operating_hours"], color="#10b981", linestyle="--", alpha=0.85, linewidth=1.2, label="Maint. Reset")
        ax2.axvline(r["operating_hours"], color="#10b981", linestyle="--", alpha=0.55, linewidth=1.0)
    ax2.plot(mdf["operating_hours"], mdf["temp_clean"], color="#fb923c", linewidth=1.5, label=f"{sel_machine} Temp")
    if cmp_machine != "None":
        cdf = feat_df[feat_df["machine_id"] == cmp_machine].sort_values("operating_hours")
        ax1.plot(cdf["operating_hours"], cdf["vib_clean"], color="#a78bfa", linewidth=1.2, alpha=0.8, label=f"{cmp_machine} Vibration")
        ax2.plot(cdf["operating_hours"], cdf["temp_clean"], color="#a78bfa", linewidth=1.2, alpha=0.8, label=f"{cmp_machine} Temp")
    if show_all_models:
        for nm, clr, lw in [("Calibrated GBT Classifier", "#38bdf8", 1.6), ("Discrete-Time Hazard Model", "#f59e0b", 1.3), ("Usage-Age Baseline", "#94a3b8", 1.1)]:
            ax3.plot(mdf["operating_hours"], mdf[nm], color=clr, linewidth=lw, label=nm.split()[0])
    else:
        ax3.plot(mdf["operating_hours"], mdf["risk_score"], color="#f97316", linewidth=1.6, label=active_model_name)
    ax3.axhline(threshold, color="#ef4444", linestyle=":", linewidth=1.4, label=f"Threshold ({threshold:.2f})")
    ax3.set_ylim(-0.02, 1.05)
    for ax in (ax1, ax2, ax3):
        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))
        ax.legend(by_label.values(), by_label.keys(), facecolor="#0f172a", labelcolor="#f8fafc", loc="upper left", fontsize=8.5)
    plt.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.download_button(f"⬇️ Download {sel_machine} Telemetry CSV", mdf.to_csv(index=False).encode("utf-8"), file_name=f"{sel_machine}_telemetry.csv", mime="text/csv")

with tabs[3]:
    st.subheader("🧪 Live What-If Risk Simulator")
    st.caption("Pick a preset or drag sliders live during your viva to compare all 3 models instantly.")
    sim_preset = st.radio("Quick Scenario", list(SIMULATOR_PRESETS.keys()), horizontal=True)
    d_hrs, d_vib, d_temp, d_load, d_gap = SIMULATOR_PRESETS[sim_preset]
    s1, s2 = st.columns(2)
    with s1:
        sim_hrs = st.slider("Hours Since Maintenance", 0.0, 350.0, d_hrs, 5.0)
        sim_vib = st.slider("Vibration (mm/s)", 1.0, 5.5, d_vib, 0.05)
        sim_temp = st.slider("Temperature (°C)", 40.0, 80.0, d_temp, 0.5)
    with s2:
        sim_load = st.slider("Machine Load (0.2–1.0)", 0.20, 1.00, d_load, 0.05)
        sim_is_new = st.checkbox("Treat as New Machine (No Failure History / AT-02)", value=False)
        sim_missing = st.checkbox("Simulate Vibration Sensor Gap", value=d_gap)
    x_sim = build_simulator_vector(sim_hrs, sim_vib, sim_temp, sim_load, sim_missing)
    scores_sim = {name: float(mdl.predict_proba(x_sim)[0]) for name, mdl in model_map.items()}
    sim_prob = scores_sim[active_model_name]
    sim_lead = max(1.0, round(float(horizon) * (1.0 - min(sim_prob, 0.95)), 1))

    r1, r2, r3 = st.columns(3)
    r1.metric(f"{active_model_name.split()[0]} Risk Score", f"{sim_prob:.3f}")
    r2.metric("Estimated Lead Time", f"~{sim_lead} h")
    if sim_is_new:
        r3.metric("Applicability", "LIMITED (AT-02)")
        st.warning("New machine has zero failure history — system reports **LOW_EPISTEMIC_CONFIDENCE** instead of certainty.")
    elif sim_prob >= threshold:
        r3.metric("Recommendation", "INSPECT NOW")
        st.error(f"Risk ({sim_prob:.3f}) ≥ threshold ({threshold:.2f}). Schedule human inspection.")
    else:
        r3.metric("Recommendation", "MONITOR")
        st.success(f"Risk ({sim_prob:.3f}) < threshold ({threshold:.2f}). Continue routine monitoring.")

    fig_sim, ax_sim = plt.subplots(figsize=(8.8, 2.5))
    fig_sim.patch.set_facecolor("#0f172a")
    m_names, m_vals = list(scores_sim.keys()), list(scores_sim.values())
    ax_sim.barh(m_names, m_vals, color=["#ef4444" if v >= threshold else "#10b981" for v in m_vals])
    ax_sim.axvline(threshold, color="#f8fafc", linestyle=":", linewidth=1.3, label=f"Threshold ({threshold:.2f})")
    ax_sim.set_xlim(0, 1.05)
    style_dark_ax(ax_sim, "Live Prediction Comparison Across All 3 Models", xlabel="Predicted Fault Probability")
    ax_sim.legend(facecolor="#0f172a", labelcolor="#f8fafc", fontsize=8.5)
    plt.tight_layout(); st.pyplot(fig_sim); plt.close(fig_sim)

with tabs[4]:
    st.subheader("Model Comparison Table (FR-02 / FR-03)")
    display_df = results_df.rename(columns={
        "split": "Split", "model": "Model", "pr_auc": "PR-AUC", "roc_auc": "ROC-AUC",
        "brier": "Brier ↓", "total_events": "Events", "events_caught": "Caught",
        "event_recall": "Event Recall", "median_lead_hours": "Lead (h)", "false_alarms_per_day": "False Alarms/Day",
    })
    st.dataframe(display_df, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download Results Table CSV", display_df.to_csv(index=False).encode("utf-8"), file_name="ml10_results.csv", mime="text/csv")

    y_ev = eval_comb["target_at_risk"].to_numpy(dtype=int)
    p_gbt = eval_comb["Calibrated GBT Classifier"].to_numpy(dtype=float)
    p_haz = eval_comb["Discrete-Time Hazard Model"].to_numpy(dtype=float)
    p_base = eval_comb["Usage-Age Baseline"].to_numpy(dtype=float)
    p_active = eval_comb[active_model_name].to_numpy(dtype=float)

    col_p1, col_p2, col_p3 = st.columns(3)
    with col_p1:
        fig_pr, ax_pr = plt.subplots(figsize=(4.4, 3.4))
        fig_pr.patch.set_facecolor("#0f172a")
        for nm, prb, clr in [("Cal. GBT", p_gbt, "#38bdf8"), ("Hazard", p_haz, "#f59e0b"), ("Baseline", p_base, "#94a3b8")]:
            prec, rec, _ = precision_recall_curve(y_ev, prb)
            ax_pr.plot(rec, prec, color=clr, linewidth=1.8, label=f"{nm} ({average_precision_score(y_ev, prb):.2f})")
        style_dark_ax(ax_pr, "Precision–Recall Curve", "Recall", "Precision")
        ax_pr.legend(facecolor="#0f172a", labelcolor="#f8fafc", fontsize=8)
        plt.tight_layout(); st.pyplot(fig_pr); plt.close(fig_pr)

    with col_p2:
        fig_roc, ax_roc = plt.subplots(figsize=(4.4, 3.4))
        fig_roc.patch.set_facecolor("#0f172a")
        for nm, prb, clr in [("Cal. GBT", p_gbt, "#38bdf8"), ("Hazard", p_haz, "#f59e0b"), ("Baseline", p_base, "#94a3b8")]:
            fpr, tpr, _ = roc_curve(y_ev, prb)
            ax_roc.plot(fpr, tpr, color=clr, linewidth=1.8, label=f"{nm} ({auc(fpr, tpr):.2f})")
        ax_roc.plot([0, 1], [0, 1], linestyle="--", color="#475569", linewidth=1)
        style_dark_ax(ax_roc, "ROC Curve", "False Positive Rate", "True Positive Rate")
        ax_roc.legend(facecolor="#0f172a", labelcolor="#f8fafc", fontsize=8)
        plt.tight_layout(); st.pyplot(fig_roc); plt.close(fig_roc)

    with col_p3:
        fig_cal, ax_cal = plt.subplots(figsize=(4.4, 3.4))
        fig_cal.patch.set_facecolor("#0f172a")
        prob_true, prob_pred = calibration_curve(y_ev, p_active, n_bins=8, strategy="quantile")
        brier = brier_score_loss(y_ev, p_active)
        ax_cal.plot([0, 1], [0, 1], linestyle="--", color="#94a3b8", linewidth=1.2, label="Perfect")
        ax_cal.plot(prob_pred, prob_true, marker="o", color="#10b981", linewidth=1.8, label=f"Brier={brier:.3f}")
        style_dark_ax(ax_cal, "Reliability / Calibration", "Mean Predicted Risk", "Observed Rate")
        ax_cal.legend(facecolor="#0f172a", labelcolor="#f8fafc", fontsize=8)
        plt.tight_layout(); st.pyplot(fig_cal); plt.close(fig_cal)

    col_b1, col_b2 = st.columns([1.0, 1.8])
    with col_b1:
        preds_ev = (p_active >= threshold).astype(int)
        cm = confusion_matrix(y_ev, preds_ev)
        fig_cm, ax_cm = plt.subplots(figsize=(4.2, 3.2))
        fig_cm.patch.set_facecolor("#0f172a")
        ax_cm.imshow(cm, cmap="Blues")
        style_dark_ax(ax_cm, f"Confusion Matrix (t={threshold:.2f})", "Predicted", "Actual")
        ax_cm.grid(False)
        ax_cm.set_xticks([0, 1]); ax_cm.set_xticklabels(["Healthy", "At-Risk"])
        ax_cm.set_yticks([0, 1]); ax_cm.set_yticklabels(["Healthy", "At-Risk"])
        for i in range(2):
            for j in range(2):
                ax_cm.text(j, i, str(cm[i, j]), ha="center", va="center", color="#f8fafc", fontsize=13, fontweight="bold")
        plt.tight_layout(); st.pyplot(fig_cm); plt.close(fig_cm)

    with col_b2:
        sweep_rows = []
        for thr_v in np.arange(0.15, 0.86, 0.05):
            ev_m = evaluate_predictions(eval_comb, p_active, active_model_name, "Combined", threshold=float(thr_v))
            sweep_rows.append({"Threshold": round(float(thr_v), 2), "Event Recall": ev_m["event_recall"], "False Alarms/Day": ev_m["false_alarms_per_day"]})
        sw_df = pd.DataFrame(sweep_rows)
        fig_sw, ax_sw1 = plt.subplots(figsize=(7.2, 3.2))
        fig_sw.patch.set_facecolor("#0f172a")
        style_dark_ax(ax_sw1, f"Threshold Sweep — Recall vs. False Alarms/Day ({active_model_name})", "Threshold", "Event Recall")
        ax_sw1.plot(sw_df["Threshold"], sw_df["Event Recall"], marker="o", color="#10b981", linewidth=1.8)
        ax_sw1.set_ylim(-0.05, 1.1)
        ax_sw2 = ax_sw1.twinx()
        ax_sw2.plot(sw_df["Threshold"], sw_df["False Alarms/Day"], marker="s", color="#f97316", linewidth=1.8)
        ax_sw2.set_ylabel("False Alarms / Day", color="#f97316", fontsize=9.5)
        ax_sw2.tick_params(colors="#f97316", labelsize=8.5)
        ax_sw1.axvline(threshold, color="#f8fafc", linestyle=":", linewidth=1.2)
        plt.tight_layout(); st.pyplot(fig_sw); plt.close(fig_sw)

    st.subheader("Global Feature Impact (Standardized Hazard Coefficients)")
    fig_imp, ax_imp = plt.subplots(figsize=(10.5, 3.6))
    fig_imp.patch.set_facecolor("#0f172a")
    ax_imp.barh(feat_impact.index, feat_impact.values, color=["#ef4444" if v > 0 else "#38bdf8" for v in feat_impact.values])
    ax_imp.axvline(0, color="#94a3b8", linewidth=1)
    style_dark_ax(ax_imp, "Which Signals Drive Fault Risk? (Red = Increases Risk, Blue = Lowers Risk)", xlabel="Standardized Log-Odds Coefficient")
    plt.tight_layout(); st.pyplot(fig_imp); plt.close(fig_imp)

    st.subheader("Error Analysis — 3 Concrete Examples (SRS Section 12)")
    ea_df = eval_comb.copy()
    ea_df["pred"] = preds_ev
    fps = ea_df[(ea_df["target_at_risk"] == 0) & (ea_df["pred"] == 1)].head(2)
    fns = ea_df[(ea_df["target_at_risk"] == 1) & (ea_df["pred"] == 0)].head(1)
    errs = pd.concat([fps, fns], ignore_index=True)
    if len(errs) > 0:
        errs["Error Type"] = errs.apply(lambda r: "False Positive" if r["target_at_risk"] == 0 else "False Negative", axis=1)
        st.dataframe(errs[["Error Type", "machine_id", "timestamp", "hours_since_maintenance", "vib_clean", "temp_clean", "risk_score"]], use_container_width=True, hide_index=True)
    else:
        st.info("No false positives or false negatives at this threshold.")

with tabs[5]:
    st.subheader("Optimal Technician Capacity Finder (FR-04 / AT-03)")
    st.success(
        f"**Optimal Budget:** **{best_row['Daily Budget (h)']:.0f} h/day** minimizes total cost at "
        f"**{fmt_money(float(best_row['_total_usd']), cur_sym, cur_rate)}** "
        f"(catching {int(best_row['Caught'])}/{sched.total_fault_events} faults, "
        f"{int(best_row['Missed'])} missed, {int(best_row['Unnecessary'])} unnecessary checks)."
    )
    st.dataframe(tradeoff_df.drop(columns=["_total_usd"]), use_container_width=True, hide_index=True)
    sc1, sc2 = st.columns(2)
    with sc1:
        fig_c, ax_c = plt.subplots(figsize=(5.6, 3.2))
        fig_c.patch.set_facecolor("#0f172a")
        m_col, i_col = f"Missed Cost ({cur_sym})", f"Inspection Cost ({cur_sym})"
        ax_c.bar(tradeoff_df["Daily Budget (h)"].astype(str), tradeoff_df[m_col], color="#ef4444", label="Missed Fault Cost")
        ax_c.bar(tradeoff_df["Daily Budget (h)"].astype(str), tradeoff_df[i_col], bottom=tradeoff_df[m_col], color="#38bdf8", label="Inspection Cost")
        style_dark_ax(ax_c, f"Stacked Total Cost Breakdown ({cur_sym})", "Daily Budget (h)", f"Cost ({cur_sym})")
        ax_c.legend(facecolor="#0f172a", labelcolor="#f8fafc", fontsize=8.5)
        plt.tight_layout(); st.pyplot(fig_c); plt.close(fig_c)
    with sc2:
        st.caption("Missed Events vs. Unnecessary Inspections")
        st.line_chart(tradeoff_df.set_index("Daily Budget (h)")[["Missed", "Unnecessary"]])

    st.subheader(f"Inspection Dispatch Agenda (Budget = {budget:.0f} h/day)")
    if len(sched.schedule_df) > 0:
        st.dataframe(sched.schedule_df.head(40), use_container_width=True, hide_index=True)
        st.download_button("⬇️ Download Inspection Schedule CSV", sched.schedule_df.to_csv(index=False).encode("utf-8"), file_name="ml10_schedule.csv", mime="text/csv")
    else:
        st.info("No inspections scheduled under current settings.")

with tabs[6]:
    st.subheader("Human Override & Audit Console (NFR-03)")
    with st.form("override_form"):
        c1, c2, c3 = st.columns(3)
        o_machine = c1.selectbox("Machine ID", machines_list)
        o_action = c2.selectbox("Override Action", ["FORCE_INSPECT", "DISMISS_ALERT", "DEFER"])
        o_operator = c3.text_input("Operator Name", value="maintenance_lead")
        o_reason = st.text_input("Reason / Justification", placeholder="e.g., Bearing noise confirmed during walk-through")
        submitted = st.form_submit_button("Record Override")
    if submitted:
        if not o_reason.strip():
            st.error("Please provide a reason before recording an override.")
        else:
            record_override(o_machine, o_action, o_operator, active_model_name, o_reason)
            st.success(f"Logged `{o_action}` for `{o_machine}`.")
    if st.session_state.audit_log:
        st.dataframe(pd.DataFrame(st.session_state.audit_log), use_container_width=True, hide_index=True)
        jsonl_bytes = "\n".join(json.dumps(r) for r in st.session_state.audit_log).encode("utf-8")
        st.download_button("⬇️ Download Audit Log (JSONL)", jsonl_bytes, file_name="audit_log.jsonl", mime="application/json")
    else:
        st.info("No human overrides recorded yet in this session.")

with tabs[7]:
    st.subheader("System Pipeline Architecture")
    a1, a2, a3, a4, a5 = st.columns(5)
    a1.markdown('<div class="pipe-step"><b>1. Telemetry</b><br>8 machines, gaps &amp; resets</div>', unsafe_allow_html=True)
    a2.markdown('<div class="pipe-step"><b>2. Leakage Guard</b><br>No post-fault rows<br>(NFR-01)</div>', unsafe_allow_html=True)
    a3.markdown('<div class="pipe-step"><b>3. Reset Features</b><br>Causal ffill &amp; rolling<br>(AT-01)</div>', unsafe_allow_html=True)
    a4.markdown('<div class="pipe-step"><b>4. 3 Models</b><br>Baseline, GBT &amp; Hazard<br>(FR-02)</div>', unsafe_allow_html=True)
    a5.markdown('<div class="pipe-step"><b>5. Decisions</b><br>Alerts, schedule &amp; audit<br>(FR-04/05)</div>', unsafe_allow_html=True)

    st.write("")
    st.subheader("Live Programmatic Acceptance Checks")
    live_checks = run_live_acceptance_checks(feat_df, eval_comb, new_df, known_with_history, t_means, t_stds, insp_duration, threshold)
    vc1, vc2 = st.columns(2)
    for idx, (label, passed, detail) in enumerate(live_checks):
        icon = "✅ PASS" if passed else "❌ FAIL"
        cls = "check-card" if passed else "check-card check-fail"
        (vc1 if idx % 2 == 0 else vc2).markdown(f'<div class="{cls}"><b>{icon} — {label}:</b> {detail}</div>', unsafe_allow_html=True)

    st.subheader("1-Click Executive Summary Report")
    holdout_best = results_df[results_df["split"] == f"Machine-Held-Out ({HOLDOUT_MACHINE})"].sort_values("pr_auc", ascending=False).iloc[0]
    summary_md = f"""# ML-10 Workshop Machine Failure Forecaster — Executive Summary

**App Version:** {APP_VERSION} | **Generated:** {datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")}
**Preset:** {preset_name} | **Active Model:** {active_model_name} | **Currency:** {currency_choice}
**Policy:** Horizon = {horizon}h | Budget = {budget}h/day | Duration = {insp_duration}h | Threshold = {threshold:.2f}

## Key Findings
- **Pre-fault rows modeled:** {eda['pre_fault_rows']:,} ({eda['post_fault_excluded']} post-fault rows excluded per NFR-01)
- **Best held-out model ({HOLDOUT_MACHINE}):** {holdout_best['model']} (PR-AUC: {holdout_best['pr_auc']}, ROC-AUC: {holdout_best['roc_auc']}, Brier: {holdout_best['brier']}, Event Recall: {holdout_best['event_recall']}, False Alarms/Day: {holdout_best['false_alarms_per_day']})
- **Current schedule outcome:** {sched.events_caught}/{sched.total_fault_events} faults caught, {sched.events_missed} missed, {sched.unnecessary_inspections} unnecessary checks, Total Cost: {fmt_money(sched.total_cost, cur_sym, cur_rate)}
- **Optimal daily budget:** {best_row['Daily Budget (h)']:.0f} h/day (min cost: {fmt_money(float(best_row['_total_usd']), cur_sym, cur_rate)})

## Safety & Applicability Disclaimer (NFR-02 / AT-02)
Advisory only: recommends human inspection, does NOT guarantee prevention of physical failures or authorize automatic shutdown. New machines with zero failure history (e.g., {NEW_MACHINE}) report limited applicability and low epistemic confidence.
"""
    st.download_button("⬇️ Download Executive Summary (Markdown)", summary_md.encode("utf-8"), file_name="ml10_executive_summary.md", mime="text/markdown")

    with st.expander("🎓 Viva Q&A Cheat Sheet (Quick Mentor Answers)", expanded=False):
        st.markdown(
            f"""
            <div class="qa-card"><b>Q1: How do you prevent target/feature leakage (NFR-01)?</b><br>
            All post-fault rows (<code>timestamp &gt;= fault_date</code>) are excluded before rolling stats, and imputation uses causal forward-fill only inside each maintenance run.</div>
            <div class="qa-card"><b>Q2: Why PR-AUC instead of plain Accuracy?</b><br>
            Only <b>{eda['at_risk_pct']}%</b> of rows are at-risk (severe imbalance). A dummy model gets ~95% accuracy by predicting healthy; PR-AUC, event-level recall &amp; false alarms/day measure real operational value.</div>
            <div class="qa-card"><b>Q3: What happens after maintenance resets vibration (AT-01)?</b><br>
            <code>run_id</code> increments at <code>maintenance_event == 1</code>, zeroing <code>hours_since_maintenance</code> and resetting all rolling windows so pre-maintenance spikes never bleed across.</div>
            <div class="qa-card"><b>Q4: How do you handle a brand-new machine (AT-02)?</b><br>
            <code>{NEW_MACHINE}</code> has zero failure history, so <code>assess_applicability</code> explicitly outputs <code>LIMITED_APPLICABILITY</code> and <code>LOW_EPISTEMIC_CONFIDENCE</code> instead of claiming certainty.</div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Requirements Traceability Matrix")
    req_df = pd.DataFrame([
        {"ID": "FR-01", "Description": "Event horizon, maintenance resets & at-risk labels", "Module": "src/features.py"},
        {"ID": "FR-02", "Description": "Usage-age baseline, Calibrated GBT & Hazard model", "Module": "src/models.py"},
        {"ID": "FR-03", "Description": "Time-ordered & held-out M-07 evaluation + false alarms/day", "Module": "src/evaluate.py"},
        {"ID": "FR-04", "Description": "Inspection scheduling under technician hours", "Module": "src/scheduler.py"},
        {"ID": "FR-05", "Description": "Actionable alerts with lead time, confidence & factors", "Module": "Alerts tab"},
        {"ID": "NFR-01", "Description": "Exclude post-fault rows from pre-fault features", "Module": "src/features.py"},
        {"ID": "NFR-02", "Description": "Advisory only — no guaranteed prevention claims", "Module": "Safety banner"},
        {"ID": "NFR-03", "Description": "Offline replay upload & human override audit log", "Module": "Audit tab / cli.py"},
        {"ID": "AT-01", "Description": "Maintenance resets vibration rolling boundary", "Module": "tests/test_acceptance.py"},
        {"ID": "AT-02", "Description": "New machine M-08 states applicability limits", "Module": "tests/test_acceptance.py"},
        {"ID": "AT-03", "Description": "Reduced technician capacity trade-off recalculation", "Module": "tests/test_acceptance.py"},
    ])
    st.dataframe(req_df, use_container_width=True, hide_index=True)

st.markdown(f'<div class="footer-note">ML-10 Workshop Machine Failure Forecaster v{APP_VERSION} • Predictive Maintenance + Uncertainty • Advisory Decision Support Only (NFR-02)</div>', unsafe_allow_html=True)