"""
ML-10 Cost-Sensitive Inspection Scheduler (FR-04, AT-03).

Simulates daily inspection scheduling under a finite technician-hour budget
and reports missed-event vs. unnecessary-inspection trade-offs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List
import pandas as pd


@dataclass
class ScheduleResult:
    daily_budget_hours: float
    inspection_duration_hours: float
    total_inspections_scheduled: int
    total_fault_events: int
    events_caught: int
    events_missed: int
    unnecessary_inspections: int
    total_cost: float
    schedule_df: pd.DataFrame


def simulate_inspection_schedule(
    df_scored: pd.DataFrame,
    daily_budget_hours: float = 4.0,
    inspection_duration_hours: float = 2.0,
    min_risk_threshold: float = 0.35,
    missed_fault_cost: float = 1000.0,
    inspection_cost: float = 120.0,
) -> ScheduleResult:
    """
    Simulate daily inspection allocation:
      - Groups alerts by calendar day.
      - Ranks machines by predicted risk_score descending.
      - Schedules up to floor(daily_budget_hours / inspection_duration_hours) inspections per day.
      - Tracks whether each uncensored fault event was inspected within the horizon before fault.
    """
    df = df_scored.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["day"] = df["timestamp"].dt.date

    # Take daily peak risk per machine
    daily_machine = (
        df.sort_values("risk_score", ascending=False)
        .groupby(["day", "machine_id"], as_index=False)
        .first()
    )

    max_inspections_per_day = int(daily_budget_hours // max(inspection_duration_hours, 0.25))
    scheduled_rows: List[Dict] = []

    for day, grp in daily_machine.groupby("day"):
        eligible = grp[grp["risk_score"] >= min_risk_threshold].sort_values("risk_score", ascending=False)
        chosen = eligible.head(max_inspections_per_day)
        for _, r in chosen.iterrows():
            scheduled_rows.append({
                "day": str(day),
                "machine_id": r["machine_id"],
                "run_id": int(r["run_id"]),
                "risk_score": round(float(r["risk_score"]), 4),
                "was_at_risk": int(r["target_at_risk"]),
                "hours_allocated": inspection_duration_hours,
            })

    schedule_df = pd.DataFrame(scheduled_rows)

    # Event-level accounting across uncensored fault runs
    fault_runs = df[df["censoring_flag"] == 0][["machine_id", "run_id"]].drop_duplicates()
    total_fault_events = len(fault_runs)

    if len(schedule_df) > 0:
        caught_runs = (
            schedule_df[schedule_df["was_at_risk"] == 1][["machine_id", "run_id"]]
            .drop_duplicates()
        )
        events_caught = len(caught_runs)
        unnecessary_inspections = int((schedule_df["was_at_risk"] == 0).sum())
    else:
        events_caught = 0
        unnecessary_inspections = 0

    events_missed = max(0, total_fault_events - events_caught)
    total_inspections = len(schedule_df)
    total_cost = (events_missed * missed_fault_cost) + (total_inspections * inspection_cost)

    return ScheduleResult(
        daily_budget_hours=daily_budget_hours,
        inspection_duration_hours=inspection_duration_hours,
        total_inspections_scheduled=total_inspections,
        total_fault_events=total_fault_events,
        events_caught=events_caught,
        events_missed=events_missed,
        unnecessary_inspections=unnecessary_inspections,
        total_cost=round(total_cost, 2),
        schedule_df=schedule_df,
    )
