# ML-10: Workshop Machine Failure Forecaster

Predictive Maintenance + Uncertainty prototype built to satisfy the **ML-10 Software Requirements Specification**.

> **Safety Notice (NFR-02):** This system recommends *human inspection only*. It does **not** guarantee prevention of physical failures and does **not** authorize automatic machine shutdown.

---

## Windows Setup (e.g. `C:\Users\MOHAMMED\.gemini\antigravity\scratch\ml10_forecaster`)

1. Extract `ml10_forecaster.zip` into:
   `C:\Users\MOHAMMED\.gemini\antigravity\scratch\ml10_forecaster`
2. Open **PowerShell** in that folder and run:

```powershell
cd C:\Users\MOHAMMED\.gemini\antigravity\scratch\ml10_forecaster
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_all.py
pytest -v
```

3. Open `artifacts\dashboard.html` in your browser to view the interactive inspection dashboard, alerts, model comparison, and visualizations.
4. Run CLI offline replay & human override (`NFR-03`):

```powershell
python -m src.cli replay --input data\raw\sensor_logs.csv --budget-hours 4.0
python -m src.cli override --machine-id M-07 --action FORCE_INSPECT --reason "Abnormal bearing noise"
```

---

## Requirement-to-Test Traceability Matrix

| Req ID | Description | Implementation | Verification |
| :--- | :--- | :--- | :--- |
| **FR-01** | Event horizon (`24h`), maintenance resets, at-risk examples | `src/features.py` | `test_at01_maintenance_reset_boundary` |
| **FR-02** | Usage-age baseline, Calibrated GBT, Discrete-Time Hazard | `src/models.py` | `artifacts/results_table.csv` |
| **FR-03** | Time-ordered & machine-held-out (`M-07`) evaluation + false alarms/day | `src/evaluate.py` | `run_all.py` |
| **FR-04** | Inspection scheduling under technician hour budget | `src/scheduler.py` | `test_at03_reduced_technician_capacity_tradeoff` |
| **FR-05** | Actionable alerts with lead time, confidence & key factors | `src/models.py`, `artifacts/dashboard.html` | `run_all.py` |
| **NFR-01** | Exclude post-fault measurements from pre-fault features | `src/features.py` | `test_nfr01_excludes_post_fault_rows` |
| **NFR-02** | No guaranteed prevention claims / advisory only | `src/models.py`, `dashboard.html` | Inspection |
| **NFR-03** | Human override, audit log (`audit_log.jsonl`), offline replay | `src/cli.py` | `python -m src.cli replay/override` |
| **AT-01** | Maintenance resets vibration readings | `src/features.py` | `tests/test_acceptance.py` |
| **AT-02** | New machine (`M-08`) with no failure history states applicability limits | `src/models.py` | `tests/test_acceptance.py` |
| **AT-03** | Reduced technician capacity recalculates policy & missed-event trade-offs | `src/scheduler.py` | `tests/test_acceptance.py` |

## Data Source Manifest
- **Source**: Disclosed synthetic workshop fleet simulator (`src/data_generator.py`), 8 machines (`M-01`..`M-08`), 120 days of hourly workshop telemetry.
- **Rules**: Wear accumulates nonlinearly with load; `maintenance_event == 1` resets wear and sensor drift; ~4% MCAR + burst sensor gaps; `M-07` is held out; `M-08` has 18 days and zero failure history; right-censored runs marked `censoring_flag = 1`.
