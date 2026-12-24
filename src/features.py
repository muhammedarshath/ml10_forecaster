"""
ML-10 Feature Engineering & Target Definition (FR-01, NFR-01, AT-01).

Key guarantees:
1. Causal imputation only (forward-fill within maintenance run, never backward-fill).
2. Hard reset boundaries at maintenance_event == 1 and post-fault repair (AT-01).
3. Strict exclusion of post-fault rows (timestamp >= fault_date) from pre-fault features/training (NFR-01).
4. Explicit missingness indicators for sensor gaps.
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
import pandas as pd


FEATURE_COLUMNS: List[str] = [
    "hours_since_maintenance",
    "operating_hours",
    "load",
    "temp_clean",
    "vib_clean",
    "temp_is_missing",
    "vib_is_missing",
    "temp_roll_mean_6h",
    "vib_roll_mean_6h",
    "vib_roll_std_6h",
    "temp_delta_6h",
    "vib_delta_6h",
    "vib_load_ratio",
    "vib_ema_12h",
]


def prepare_features_and_targets(
    raw_df: pd.DataFrame,
    horizon_hours: float = 24.0,
    exclude_post_fault: bool = True,
) -> pd.DataFrame:
    """
    Transform raw telemetry into leakage-free, reset-aware modeling records.
    """
    df = raw_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"])
    df["fault_date_dt"] = pd.to_datetime(df["fault_date"], errors="coerce")
    df = df.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

    # Identify post-fault rows (NFR-01): timestamp >= fault_date when uncensored
    df["is_post_fault"] = (
        (df["censoring_flag"] == 0)
        & df["fault_date_dt"].notna()
        & (df["timestamp"] >= df["fault_date_dt"])
    )

    if exclude_post_fault:
        df = df[~df["is_post_fault"]].copy().reset_index(drop=True)

    # Build run_id per machine that resets on maintenance_event == 1 OR after a fault_date change
    run_ids = np.zeros(len(df), dtype=int)
    hours_since_maint = np.zeros(len(df), dtype=float)

    for machine_id, idx in df.groupby("machine_id", sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=int)
        m_events = df.loc[pos, "maintenance_event"].to_numpy()
        op_hrs = df.loc[pos, "operating_hours"].to_numpy()
        f_dates = df.loc[pos, "fault_date"].fillna("").to_numpy()

        cur_run = 0
        run_start_hr = op_hrs[0]
        for k, row_i in enumerate(pos):
            if k > 0 and (m_events[k] == 1 or f_dates[k] != f_dates[k - 1]):
                cur_run += 1
                run_start_hr = op_hrs[k]
            run_ids[row_i] = cur_run
            hours_since_maint[row_i] = max(0.0, float(op_hrs[k] - run_start_hr))

    df["run_id"] = run_ids
    df["hours_since_maintenance"] = hours_since_maint

    # Compute time-to-fault in operating hours within each uncensored run
    df["hours_to_fault"] = np.nan
    for (m_id, r_id), idx in df.groupby(["machine_id", "run_id"], sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=int)
        sub = df.loc[pos]
        if (sub["censoring_flag"] == 0).any() and sub["fault_date_dt"].notna().any():
            # Fault occurs at the end of the run (1h after last pre-fault op hour)
            max_pre_op = float(sub["operating_hours"].max()) + 1.0
            df.loc[pos, "hours_to_fault"] = max_pre_op - sub["operating_hours"]

    # FR-01: At-risk label within (0, horizon_hours] operating hours
    df["target_at_risk"] = (
        (df["censoring_flag"] == 0)
        & df["hours_to_fault"].notna()
        & (df["hours_to_fault"] > 0.0)
        & (df["hours_to_fault"] <= horizon_hours)
    ).astype(int)

    # Missingness indicators before causal imputation
    df["temp_is_missing"] = df["temperature"].isna().astype(int)
    df["vib_is_missing"] = df["vibration"].isna().astype(int)

    # Causal imputation & rolling features strictly within (machine_id, run_id) -> AT-01
    df["temp_clean"] = np.nan
    df["vib_clean"] = np.nan
    df["temp_roll_mean_6h"] = np.nan
    df["vib_roll_mean_6h"] = np.nan
    df["vib_roll_std_6h"] = np.nan
    df["temp_delta_6h"] = np.nan
    df["vib_delta_6h"] = np.nan
    df["vib_ema_12h"] = np.nan

    global_temp_med = float(df["temperature"].median()) if df["temperature"].notna().any() else 50.0
    global_vib_med = float(df["vibration"].median()) if df["vibration"].notna().any() else 1.8

    for (m_id, r_id), idx in df.groupby(["machine_id", "run_id"], sort=False).groups.items():
        pos = np.asarray(list(idx), dtype=int)
        t_series = df.loc[pos, "temperature"].ffill().fillna(global_temp_med)
        v_series = df.loc[pos, "vibration"].ffill().fillna(global_vib_med)

        df.loc[pos, "temp_clean"] = t_series.values
        df.loc[pos, "vib_clean"] = v_series.values
        df.loc[pos, "temp_roll_mean_6h"] = t_series.rolling(6, min_periods=1).mean().values
        df.loc[pos, "vib_roll_mean_6h"] = v_series.rolling(6, min_periods=1).mean().values
        df.loc[pos, "vib_roll_std_6h"] = v_series.rolling(6, min_periods=1).std().fillna(0.0).values
        df.loc[pos, "temp_delta_6h"] = (t_series - t_series.shift(6).fillna(t_series.iloc[0])).values
        df.loc[pos, "vib_delta_6h"] = (v_series - v_series.shift(6).fillna(v_series.iloc[0])).values
        df.loc[pos, "vib_ema_12h"] = v_series.ewm(span=12, adjust=False).mean().values

    df["vib_load_ratio"] = df["vib_clean"] / np.clip(df["load"], 0.15, None)

    return df


def get_feature_matrix(df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
    X = df[FEATURE_COLUMNS].to_numpy(dtype=float)
    y = df["target_at_risk"].to_numpy(dtype=int)
    return X, y
