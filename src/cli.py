"""
ML-10 CLI, Offline Replay & Human Override Audit Logger (NFR-03, Task T6).
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
import sys
import joblib
import pandas as pd

from src.features import prepare_features_and_targets, get_feature_matrix
from src.models import build_actionable_alerts
from src.scheduler import simulate_inspection_schedule


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = ROOT / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "model_bundle.joblib"
AUDIT_LOG_PATH = ARTIFACTS_DIR / "audit_log.jsonl"


def log_audit_event(event_type: str, payload: dict) -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    record = {
        "logged_at_utc": datetime.now(timezone.utc).isoformat(),
        "event_type": event_type,
        "payload": payload,
    }
    with AUDIT_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def cmd_replay(args: argparse.Namespace) -> int:
    csv_path = Path(args.input)
    if not csv_path.exists():
        print(f"[ERROR] Input CSV not found: {csv_path}", file=sys.stderr)
        return 2
    if not MODEL_PATH.exists():
        print(f"[ERROR] Saved model bundle not found at {MODEL_PATH}. Run `python run_all.py` first.", file=sys.stderr)
        return 2
    if args.budget_hours <= 0:
        print("[ERROR] --budget-hours must be positive.", file=sys.stderr)
        return 2

    bundle = joblib.load(MODEL_PATH)
    raw_df = pd.read_csv(csv_path)
    required = {
        "machine_id", "timestamp", "operating_hours", "temperature",
        "vibration", "load", "maintenance_event", "fault_date", "censoring_flag"
    }
    missing_cols = required - set(raw_df.columns)
    if missing_cols:
        print(f"[ERROR] Missing required schema columns: {sorted(missing_cols)}", file=sys.stderr)
        return 2

    feat_df = prepare_features_and_targets(raw_df, horizon_hours=bundle["horizon_hours"])
    X, _ = get_feature_matrix(feat_df)
    probs = bundle["gbt_model"].predict_proba(X)

    alerts = build_actionable_alerts(
        feat_df,
        probs,
        known_machines_with_history=bundle["known_machines_with_history"],
        train_means=bundle["train_means"],
        train_stds=bundle["train_stds"],
        horizon_hours=bundle["horizon_hours"],
        threshold=args.threshold,
    )

    scored = feat_df.copy()
    scored["risk_score"] = probs
    sched = simulate_inspection_schedule(scored, daily_budget_hours=args.budget_hours)

    print(f"=== Offline Replay Complete ({len(feat_df)} pre-fault rows) ===")
    print(f"Model Version: {bundle['version']} | Horizon: {bundle['horizon_hours']}h")
    print(f"Alerts >= {args.threshold:.2f}: {len(alerts)}")
    for a in alerts[:10]:
        print(
            f"  - {a.machine_id} @ {a.timestamp} | risk={a.risk_score:.3f} | "
            f"lead~{a.estimated_lead_hours}h | {a.confidence_label} | {a.applicability_status}"
        )
        print(f"    factors: {', '.join(a.key_factors)}")
    print(
        f"\nSchedule (budget={args.budget_hours}h/day): "
        f"scheduled={sched.total_inspections_scheduled}, "
        f"caught={sched.events_caught}/{sched.total_fault_events}, "
        f"missed={sched.events_missed}, cost=${sched.total_cost:.2f}"
    )

    log_audit_event("OFFLINE_REPLAY", {
        "input": str(csv_path),
        "budget_hours": args.budget_hours,
        "alerts_count": len(alerts),
        "events_caught": sched.events_caught,
        "events_missed": sched.events_missed,
    })
    return 0


def cmd_override(args: argparse.Namespace) -> int:
    if not args.machine_id or not args.reason:
        print("[ERROR] --machine-id and --reason are required for human override.", file=sys.stderr)
        return 2
    log_audit_event("HUMAN_OVERRIDE", {
        "machine_id": args.machine_id,
        "action": args.action,
        "operator": args.operator,
        "reason": args.reason,
    })
    print(f"Recorded human override for {args.machine_id} ({args.action}) in {AUDIT_LOG_PATH}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="ML-10 Workshop Machine Failure Forecaster CLI")
    sub = p.add_subparsers(dest="command", required=True)

    r = sub.add_parser("replay", help="Run explicit offline replay on telemetry CSV (NFR-03)")
    r.add_argument("--input", required=True, help="Path to telemetry CSV")
    r.add_argument("--budget-hours", type=float, default=4.0, help="Daily technician hours")
    r.add_argument("--threshold", type=float, default=0.45, help="Alert risk threshold")
    r.set_defaults(func=cmd_replay)

    o = sub.add_parser("override", help="Record human override in audit log (NFR-03)")
    o.add_argument("--machine-id", required=True)
    o.add_argument("--action", choices=["DISMISS_ALERT", "FORCE_INSPECT", "DEFER"], required=True)
    o.add_argument("--operator", default="maintenance_lead")
    o.add_argument("--reason", required=True)
    o.set_defaults(func=cmd_override)
    return p


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
