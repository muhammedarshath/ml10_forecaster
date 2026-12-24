"""
ML-10 Workshop Machine Failure Forecaster
Synthetic Sensor Simulator with Disclosed Generation Rules (SRS Section 05).

Schema:
    machine_id, timestamp, operating_hours, temperature, vibration, load,
    maintenance_event, fault_date, censoring_flag
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional
import numpy as np
import pandas as pd


@dataclass
class SimulatorConfig:
    seed: int = 42
    start_date: str = "2026-01-01 08:00:00"
    n_days: int = 120
    missing_rate: float = 0.04
    horizon_hours: float = 24.0


def simulate_workshop_fleet(config: Optional[SimulatorConfig] = None) -> pd.DataFrame:
    """
    Generate time-indexed workshop machine telemetry with:
      - Severe class imbalance (rare faults)
      - Sensor gaps (missing temperature/vibration)
      - Post-maintenance resets (AT-01)
      - Right-censored runs (censoring_flag = 1)
      - Holdout machine M-07 (Section 08)
      - Brand-new machine M-08 with zero failure history (AT-02)
      - Post-fault rows (to verify NFR-01 leakage exclusion)
    """
    cfg = config or SimulatorConfig()
    rng = np.random.default_rng(cfg.seed)
    start_ts = pd.Timestamp(cfg.start_date)

    # Machine profiles: (machine_id, n_days, fault_rate_scale, has_failures)
    machines = [
        ("M-01", cfg.n_days, 1.00, True),
        ("M-02", cfg.n_days, 1.15, True),
        ("M-03", cfg.n_days, 0.90, True),
        ("M-04", cfg.n_days, 1.10, True),
        ("M-05", cfg.n_days, 0.85, True),
        ("M-06", cfg.n_days, 1.05, True),
        ("M-07", cfg.n_days, 1.00, True),   # Withheld / holdout machine
        ("M-08", 18, 0.00, False),          # New machine: no failure history (AT-02)
    ]

    all_rows: List[Dict] = []

    for m_idx, (machine_id, m_days, rate_scale, can_fail) in enumerate(machines):
        base_temp = 48.0 + rng.normal(0, 1.5)
        base_vib = 1.6 + rng.normal(0, 0.12)
        cum_op_hours = 0.0 if machine_id == "M-08" else float(rng.integers(120, 450))

        # Run state
        wear = 0.0
        # Failure threshold in internal wear units (~220-340 op hours)
        wear_limit = rng.uniform(220.0, 340.0) / max(rate_scale, 0.5)
        scheduled_pm_hours = rng.uniform(180.0, 260.0)
        hours_since_pm = 0.0
        fault_active_ts: Optional[pd.Timestamp] = None
        post_fault_steps = 0

        # Build hourly workshop timestamps (12 active hours per day: 08:00..19:00)
        timestamps: List[pd.Timestamp] = []
        day_offset = (cfg.n_days - m_days) if machine_id == "M-08" else 0
        for d in range(day_offset, cfg.n_days):
            day_base = start_ts + pd.Timedelta(days=d)
            active_hours = int(rng.integers(10, 14))
            for h in range(active_hours):
                timestamps.append(day_base + pd.Timedelta(hours=h))

        # Track run segments to backfill fault_date / censoring_flag per run
        run_rows: List[Dict] = []

        def flush_run(segment: List[Dict], f_date: Optional[pd.Timestamp], censored: int) -> None:
            for r in segment:
                r["fault_date"] = f_date.strftime("%Y-%m-%d %H:%M:%S") if f_date is not None else ""
                r["censoring_flag"] = censored
                all_rows.append(r)

        for ts in timestamps:
            dt = 1.0
            cum_op_hours += dt
            hours_since_pm += dt

            load = float(np.clip(rng.normal(0.62, 0.18), 0.20, 1.00))
            maint_event = 0

            # If currently in post-fault state (1-2h before shutdown/repair)
            if fault_active_ts is not None:
                post_fault_steps += 1
                temp = base_temp + 24.0 + 6.0 * load + rng.normal(0, 1.5)
                vib = base_vib + 4.8 + 1.2 * load + rng.normal(0, 0.35)
                run_rows.append({
                    "machine_id": machine_id,
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "operating_hours": round(cum_op_hours, 2),
                    "temperature": round(temp, 3),
                    "vibration": round(vib, 4),
                    "load": round(load, 3),
                    "maintenance_event": 0,
                })
                if post_fault_steps >= 2:
                    # Corrective maintenance after fault
                    flush_run(run_rows, fault_active_ts, censored=0)
                    run_rows = []
                    fault_active_ts = None
                    post_fault_steps = 0
                    wear = 0.0
                    hours_since_pm = 0.0
                    wear_limit = rng.uniform(220.0, 340.0) / max(rate_scale, 0.5)
                    scheduled_pm_hours = rng.uniform(180.0, 260.0)
                continue

            # Advance wear nonlinearly with load
            wear_increment = (0.75 + 0.55 * load) * rate_scale * rng.uniform(0.85, 1.15)
            wear += wear_increment

            # Preventive maintenance reset before fault if scheduled PM hits
            if hours_since_pm >= scheduled_pm_hours and wear < wear_limit * 0.96:
                maint_event = 1
                # Flush previous censored run
                if run_rows:
                    flush_run(run_rows, None, censored=1)
                    run_rows = []
                wear = 0.0
                hours_since_pm = 0.0
                wear_limit = rng.uniform(220.0, 340.0) / max(rate_scale, 0.5)
                scheduled_pm_hours = rng.uniform(190.0, 270.0)

            # Compute degradation ratio
            deg = np.clip(wear / max(wear_limit, 1.0), 0.0, 1.2)
            # Exponential-like rise near end of life
            vib_drift = 0.35 * deg + 2.6 * (max(0.0, deg - 0.55) ** 2.1)
            temp_drift = 3.5 * deg + 16.0 * (max(0.0, deg - 0.55) ** 2.0)

            temp = base_temp + temp_drift + 4.5 * load + rng.normal(0, 1.1)
            vib = base_vib + vib_drift + 0.45 * load + rng.normal(0, 0.14)

            row = {
                "machine_id": machine_id,
                "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                "operating_hours": round(cum_op_hours, 2),
                "temperature": round(temp, 3),
                "vibration": round(vib, 4),
                "load": round(load, 3),
                "maintenance_event": maint_event,
            }
            run_rows.append(row)

            # Trigger fault if wear exceeds limit and machine can fail
            if can_fail and wear >= wear_limit:
                fault_active_ts = ts
                post_fault_steps = 0

        # End of observation window -> remaining run is right-censored
        if run_rows:
            if fault_active_ts is not None:
                flush_run(run_rows, fault_active_ts, censored=0)
            else:
                flush_run(run_rows, None, censored=1)

    df = pd.DataFrame(all_rows)
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

    # Inject sensor gaps (MCAR + short burst dropouts), never touching timestamps or labels
    n = len(df)
    temp_mask = rng.random(n) < cfg.missing_rate
    vib_mask = rng.random(n) < cfg.missing_rate
    # Add a few 3-hour sensor gap bursts
    for _ in range(12):
        idx = int(rng.integers(0, max(1, n - 4)))
        vib_mask[idx:idx + 3] = True

    df.loc[temp_mask, "temperature"] = np.nan
    df.loc[vib_mask, "vibration"] = np.nan

    return df


def save_raw_dataset(out_path: Path, config: Optional[SimulatorConfig] = None) -> pd.DataFrame:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df = simulate_workshop_fleet(config)
    df.to_csv(out_path, index=False)
    return df


if __name__ == "__main__":
    raw_path = Path(__file__).resolve().parents[1] / "data" / "raw" / "sensor_logs.csv"
    df = save_raw_dataset(raw_path)
    print(f"Saved {len(df)} rows across {df['machine_id'].nunique()} machines to {raw_path}")
