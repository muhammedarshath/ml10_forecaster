"""
ML-10 Models, Uncertainty & Applicability Limits (FR-02, FR-05, AT-02).

Compares three distinct methods:
1. UsageAgeBaseline: rule/logistic baseline using only hours_since_maintenance.
2. CalibratedGBTModel: HistGradientBoostingClassifier + isotonic/sigmoid calibration.
3. DiscreteHazardModel: Standardized L2-penalized Logistic Regression (discrete-time hazard).

Includes:
- Epistemic uncertainty & applicability limit detection (AT-02: new machine with no failure history).
- Actionable alert formatting with estimated lead time, confidence tier, and top key factors (FR-05).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Set
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

from src.features import FEATURE_COLUMNS


@dataclass
class AlertRecord:
    machine_id: str
    timestamp: str
    risk_score: float
    estimated_lead_hours: float
    confidence_label: str
    applicability_status: str
    key_factors: List[str]
    disclaimer: str = (
        "Advisory only: recommends inspection, does NOT guarantee failure prevention "
        "or authorize automatic shutdown (NFR-02)."
    )


class UsageAgeBaseline:
    """FR-02 Baseline: predicts fault risk purely from hours_since_maintenance."""

    name = "Usage-Age Baseline"

    def __init__(self, age_idx: int = 0):
        self.age_idx = age_idx
        self.model = LogisticRegression(class_weight="balanced", random_state=42)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "UsageAgeBaseline":
        self.model.fit(X[:, [self.age_idx]], y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X[:, [self.age_idx]])[:, 1]


class CalibratedGBTModel:
    """FR-02 Classification Model: Calibrated HistGradientBoostingClassifier."""

    name = "Calibrated GBT Classifier"

    def __init__(self, random_state: int = 42):
        base = HistGradientBoostingClassifier(
            max_iter=120,
            max_depth=4,
            learning_rate=0.06,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=random_state,
        )
        self.model = CalibratedClassifierCV(base, method="sigmoid", cv=3)
        self.feature_means_: np.ndarray | None = None
        self.feature_stds_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "CalibratedGBTModel":
        self.feature_means_ = np.mean(X, axis=0)
        self.feature_stds_ = np.where(np.std(X, axis=0) > 1e-6, np.std(X, axis=0), 1.0)
        self.model.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


class DiscreteHazardModel:
    """FR-02 Third Method: Discrete-Time Hazard Logistic Model with standardized features."""

    name = "Discrete-Time Hazard Model"

    def __init__(self, random_state: int = 42):
        self.pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, class_weight="balanced", max_iter=500, random_state=random_state)),
        ])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DiscreteHazardModel":
        self.pipe.fit(X, y)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self.pipe.predict_proba(X)[:, 1]


def assess_applicability(
    row: pd.Series,
    known_machines_with_history: Set[str],
    train_means: np.ndarray,
    train_stds: np.ndarray,
) -> Dict[str, str]:
    """
    AT-02: Detect when a machine has no failure history or is out-of-distribution,
    returning explicit applicability limits instead of asserting false certainty.
    """
    m_id = str(row["machine_id"])
    x_vec = row[FEATURE_COLUMNS].to_numpy(dtype=float)
    z_max = float(np.max(np.abs((x_vec - train_means) / train_stds)))

    if m_id not in known_machines_with_history:
        return {
            "applicability_status": "LIMITED_APPLICABILITY (New machine / zero failure history)",
            "confidence_label": "LOW_EPISTEMIC_CONFIDENCE",
        }
    if z_max > 4.0:
        return {
            "applicability_status": f"OUT_OF_DISTRIBUTION (max |z|={z_max:.1f})",
            "confidence_label": "LOW_CONFIDENCE_OOD",
        }
    prob = float(row.get("risk_score", 0.0))
    if prob >= 0.70:
        conf = "HIGH_CONFIDENCE"
    elif prob >= 0.40:
        conf = "MODERATE_CONFIDENCE"
    else:
        conf = "LOW_RISK_UNCERTAIN"
    return {
        "applicability_status": "IN_DISTRIBUTION",
        "confidence_label": conf,
    }


def extract_key_factors(
    row: pd.Series,
    train_means: np.ndarray,
    train_stds: np.ndarray,
    top_k: int = 3,
) -> List[str]:
    """Compute top-k standardized feature deviations for explainable alerts (FR-05)."""
    x_vec = row[FEATURE_COLUMNS].to_numpy(dtype=float)
    z_scores = (x_vec - train_means) / train_stds
    # Ignore missingness indicators unless actually missing
    ranked_idx = np.argsort(np.abs(z_scores))[::-1]
    factors: List[str] = []
    for i in ranked_idx:
        fname = FEATURE_COLUMNS[i]
        if fname.endswith("_is_missing") and x_vec[i] == 0:
            continue
        factors.append(f"{fname}={x_vec[i]:.2f} (z={z_scores[i]:+.1f})")
        if len(factors) >= top_k:
            break
    return factors


def build_actionable_alerts(
    df: pd.DataFrame,
    probs: np.ndarray,
    known_machines_with_history: Set[str],
    train_means: np.ndarray,
    train_stds: np.ndarray,
    horizon_hours: float = 24.0,
    threshold: float = 0.45,
) -> List[AlertRecord]:
    """Generate FR-05 actionable alerts with lead time, confidence, and key factors."""
    scored = df.copy()
    scored["risk_score"] = probs
    alerts: List[AlertRecord] = []

    candidates = scored[scored["risk_score"] >= threshold].sort_values("risk_score", ascending=False)
    for _, row in candidates.iterrows():
        app = assess_applicability(row, known_machines_with_history, train_means, train_stds)
        # Estimate remaining lead time inversely proportional to risk score within horizon
        est_lead = max(1.0, round(horizon_hours * (1.0 - min(float(row["risk_score"]), 0.95)), 1))
        factors = extract_key_factors(row, train_means, train_stds, top_k=3)
        alerts.append(
            AlertRecord(
                machine_id=str(row["machine_id"]),
                timestamp=str(row["timestamp"]),
                risk_score=round(float(row["risk_score"]), 4),
                estimated_lead_hours=est_lead,
                confidence_label=app["confidence_label"],
                applicability_status=app["applicability_status"],
                key_factors=factors,
            )
        )
    return alerts
