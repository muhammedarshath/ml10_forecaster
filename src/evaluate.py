"""
ML-10 Evaluation, EDA Visualizations & Inspection Dashboard (FR-03, FR-05, NFR-02).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import average_precision_score, roc_auc_score

from src.models import AlertRecord


def evaluate_predictions(
    df_eval: pd.DataFrame,
    probs: np.ndarray,
    model_name: str,
    split_name: str,
    threshold: float = 0.45,
) -> Dict:
    """Compute row-level and event-level metrics including false alarms/day and lead time."""
    y_true = df_eval["target_at_risk"].to_numpy(dtype=int)
    preds = (probs >= threshold).astype(int)

    pr_auc = float(average_precision_score(y_true, probs)) if y_true.sum() > 0 else 0.0
    roc_auc = float(roc_auc_score(y_true, probs)) if len(np.unique(y_true)) > 1 else 0.5

    # Event-level recall & lead time across uncensored fault runs
    scored = df_eval.copy()
    scored["prob"] = probs
    scored["pred"] = preds
    scored["day"] = pd.to_datetime(scored["timestamp"]).dt.date

    fault_runs = scored[scored["censoring_flag"] == 0][["machine_id", "run_id"]].drop_duplicates()
    total_events = len(fault_runs)
    caught_events = 0
    lead_times: List[float] = []

    for _, fr in fault_runs.iterrows():
        sub = scored[
            (scored["machine_id"] == fr["machine_id"])
            & (scored["run_id"] == fr["run_id"])
            & (scored["target_at_risk"] == 1)
        ]
        hits = sub[sub["pred"] == 1]
        if len(hits) > 0:
            caught_events += 1
            lead_times.append(float(hits["hours_to_fault"].max()))

    event_recall = (caught_events / total_events) if total_events > 0 else 0.0
    median_lead = float(np.median(lead_times)) if lead_times else 0.0

    # False alarms per day (machine-days where pred==1 on non-at-risk rows)
    n_days = max(1, scored["day"].nunique())
    fp_days = scored[(scored["target_at_risk"] == 0) & (scored["pred"] == 1)][["day", "machine_id"]].drop_duplicates()
    false_alarms_per_day = len(fp_days) / n_days

    return {
        "split": split_name,
        "model": model_name,
        "pr_auc": round(pr_auc, 4),
        "roc_auc": round(roc_auc, 4),
        "total_events": int(total_events),
        "events_caught": int(caught_events),
        "event_recall": round(event_recall, 4),
        "median_lead_hours": round(median_lead, 2),
        "false_alarms_per_day": round(false_alarms_per_day, 3),
    }


def generate_visualizations(
    raw_df: pd.DataFrame,
    feat_df: pd.DataFrame,
    results_df: pd.DataFrame,
    tradeoff_rows: List[Dict],
    out_dir: Path,
) -> None:
    """Generate labelled EDA & evaluation plots (SRS Section 12)."""
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. EDA: Sensor distributions by at-risk vs healthy
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    healthy = feat_df[feat_df["target_at_risk"] == 0]
    at_risk = feat_df[feat_df["target_at_risk"] == 1]
    axes[0].hist(healthy["vib_clean"], bins=35, alpha=0.65, density=True, label="Healthy")
    axes[0].hist(at_risk["vib_clean"], bins=25, alpha=0.70, density=True, label="At-Risk (<=24h)")
    axes[0].set_title("Vibration Distribution: Healthy vs At-Risk")
    axes[0].set_xlabel("Vibration (mm/s)")
    axes[0].set_ylabel("Density")
    axes[0].legend()

    axes[1].hist(healthy["temp_clean"], bins=35, alpha=0.65, density=True, label="Healthy")
    axes[1].hist(at_risk["temp_clean"], bins=25, alpha=0.70, density=True, label="At-Risk (<=24h)")
    axes[1].set_title("Temperature Distribution: Healthy vs At-Risk")
    axes[1].set_xlabel("Temperature (C)")
    axes[1].set_ylabel("Density")
    axes[1].legend()
    plt.tight_layout()
    plt.savefig(out_dir / "eda_distributions.png", dpi=140)
    plt.close(fig)

    # 2. Maintenance reset trace on M-01
    m1 = feat_df[feat_df["machine_id"] == "M-01"].head(320)
    fig, ax1 = plt.subplots(figsize=(11, 4.0))
    ax1.plot(m1["operating_hours"], m1["vib_clean"], color="#1f77b4", label="Vibration (cleaned)")
    resets = m1[m1["maintenance_event"] == 1]
    for _, r in resets.iterrows():
        ax1.axvline(r["operating_hours"], color="#2ca02c", linestyle="--", alpha=0.85, label="Maintenance Reset")
    handles, labels = ax1.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    ax1.legend(by_label.values(), by_label.keys())
    ax1.set_title("M-01 Vibration Trajectory & Post-Maintenance Resets")
    ax1.set_xlabel("Cumulative Operating Hours")
    ax1.set_ylabel("Vibration (mm/s)")
    plt.tight_layout()
    plt.savefig(out_dir / "maintenance_reset_trace.png", dpi=140)
    plt.close(fig)

    # 3. Model comparison bar chart (PR-AUC & Event Recall on Holdout M-07)
    holdout = results_df[results_df["split"] == "Machine-Held-Out (M-07)"]
    fig, ax = plt.subplots(figsize=(8.5, 4.2))
    x = np.arange(len(holdout))
    w = 0.35
    ax.bar(x - w / 2, holdout["pr_auc"], width=w, label="PR-AUC", color="#2b5c8f")
    ax.bar(x + w / 2, holdout["event_recall"], width=w, label="Event Recall", color="#e07a5f")
    ax.set_xticks(x)
    ax.set_xticklabels(holdout["model"], rotation=10)
    ax.set_ylim(0, 1.08)
    ax.set_title("Model Comparison on Held-Out Machine (M-07)")
    ax.set_ylabel("Score")
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "model_comparison.png", dpi=140)
    plt.close(fig)

    # 4. Technician capacity trade-off (AT-03)
    tdf = pd.DataFrame(tradeoff_rows)
    fig, ax = plt.subplots(figsize=(8.5, 4.0))
    ax.plot(tdf["daily_budget_hours"], tdf["events_missed"], marker="o", label="Missed Fault Events", color="#d62728")
    ax.plot(tdf["daily_budget_hours"], tdf["unnecessary_inspections"], marker="s", label="Unnecessary Inspections", color="#1f77b4")
    ax.set_title("Technician Capacity vs. Missed Events & Inspections (AT-03)")
    ax.set_xlabel("Daily Technician Budget (hours)")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "schedule_tradeoff.png", dpi=140)
    plt.close(fig)


def write_html_dashboard(
    alerts: List[AlertRecord],
    results_df: pd.DataFrame,
    tradeoff_rows: List[Dict],
    out_path: Path,
) -> None:
    """Write a self-contained HTML Inspection Dashboard (FR-05, NFR-02)."""
    alert_rows_html = ""
    for a in alerts[:25]:
        factors_str = "<br>".join(a.key_factors)
        alert_rows_html += (
            f"<tr>"
            f"<td><b>{a.machine_id}</b></td>"
            f"<td>{a.timestamp}</td>"
            f"<td>{a.risk_score:.3f}</td>"
            f"<td>{a.estimated_lead_hours:.1f} h</td>"
            f"<td><span class='badge'>{a.confidence_label}</span></td>"
            f"<td>{a.applicability_status}</td>"
            f"<td><code>{factors_str}</code></td>"
            f"</tr>\n"
        )

    metrics_html = results_df.to_html(index=False, classes="tbl")
    tradeoff_html = pd.DataFrame(tradeoff_rows).to_html(index=False, classes="tbl")

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>ML-10 Workshop Machine Failure Forecaster Dashboard</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; margin: 28px; background: #f8fafc; color: #0f172a; }}
    .banner {{ background: #fff7ed; border-left: 5px solid #ea580c; padding: 12px 16px; margin-bottom: 20px; border-radius: 4px; }}
    h1, h2 {{ color: #1e293b; }}
    .tbl {{ border-collapse: collapse; width: 100%; background: #fff; margin-bottom: 24px; font-size: 14px; }}
    .tbl th, .tbl td {{ border: 1px solid #cbd5e1; padding: 8px 10px; text-align: left; vertical-align: top; }}
    .tbl th {{ background: #1e293b; color: #fff; }}
    .badge {{ background: #e2e8f0; padding: 2px 6px; border-radius: 4px; font-size: 12px; font-weight: 600; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .card {{ background: #fff; padding: 14px; border: 1px solid #e2e8f0; border-radius: 6px; }}
    img {{ max-width: 100%; height: auto; }}
  </style>
</head>
<body>
  <h1>ML-10: Workshop Machine Failure Forecaster</h1>
  <div class="banner">
    <strong>Safety &amp; Scope Notice (NFR-02):</strong>
    This system recommends <em>human inspection only</em>. It does <strong>not</strong> guarantee prevention of physical failures
    and does <strong>not</strong> authorize automatic machine shutdown. Human override and audit logging are enabled via CLI.
  </div>

  <h2>Actionable Inspection Alerts (Top 25)</h2>
  <table class="tbl">
    <thead>
      <tr>
        <th>Machine</th><th>Timestamp</th><th>Risk Score</th><th>Est. Lead Time</th>
        <th>Confidence</th><th>Applicability Status</th><th>Key Contributing Factors</th>
      </tr>
    </thead>
    <tbody>
      {alert_rows_html}
    </tbody>
  </table>

  <h2>Model Evaluation (Time-Ordered &amp; Machine-Held-Out)</h2>
  {metrics_html}

  <h2>Technician Capacity Trade-Off (FR-04 / AT-03)</h2>
  {tradeoff_html}

  <h2>Visual Evidence</h2>
  <div class="grid">
    <div class="card"><img src="eda_distributions.png" alt="EDA Distributions" /></div>
    <div class="card"><img src="maintenance_reset_trace.png" alt="Maintenance Reset Trace" /></div>
    <div class="card"><img src="model_comparison.png" alt="Model Comparison" /></div>
    <div class="card"><img src="schedule_tradeoff.png" alt="Schedule Tradeoff" /></div>
  </div>
</body>
</html>
"""
    out_path.write_text(html, encoding="utf-8")
