"""
EHR Clinical Decision Support (CDS) Microservice (FastAPI)
Serves the trained BRFSS 2024 LightGBM CDS model (models/brfss_diabetes_lgbm.joblib),
maps clinical & SDOH intake payloads to the 39 BRFSS features (using training medians
for unspecified CDC survey items), and returns triage tier + top-3 LightGBM pred_contrib drivers.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import joblib
import numpy as np
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

ROOT_DIR = Path(__file__).resolve().parent.parent
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "brfss_diabetes_lgbm.joblib"

app = FastAPI(title="BRFSS Diabetes Risk CDS API", version="1.0.0")


class PatientIntake(BaseModel):
    age_cont: Optional[float] = Field(default=None, ge=18.0, le=100.0)
    age_mid: Optional[float] = Field(default=None, ge=18.0, le=100.0)
    age_group: Optional[float] = Field(default=None, ge=1.0, le=13.0)
    sex: Optional[float] = Field(default=None, ge=1.0, le=2.0)
    race_ethnicity: Optional[float] = Field(default=None, ge=1.0, le=8.0)

    income: Optional[float] = Field(default=5.0, ge=1.0, le=11.0)
    education: Optional[float] = Field(default=4.0, ge=1.0, le=6.0)
    employment: Optional[float] = Field(default=None, ge=1.0, le=8.0)
    food_insecurity: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    cant_pay_bills: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    utility_threat: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    transport_barrier: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    food_stamps: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)

    health_coverage: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    cost_barrier: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    personal_doctor: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    last_checkup: Optional[float] = Field(default=None, ge=1.0, le=8.0)

    physical_inactivity: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    smoking_history: Optional[float] = Field(default=None, ge=0.0, le=1.0)
    alcohol_use: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    bmi: float = Field(default=28.0, ge=12.0, le=95.0)
    general_health: float = Field(default=3.0, ge=1.0, le=5.0)
    phys_health_days: Optional[float] = Field(default=None, ge=0.0, le=30.0)
    mental_health_days: Optional[float] = Field(default=None, ge=0.0, le=30.0)

    heart_attack: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    coronary_heart_disease: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    stroke: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    kidney_disease: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    arthritis: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    copd: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    asthma: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    depression: Optional[float] = Field(default=0.0, ge=0.0, le=1.0)
    comorbidity_count: Optional[float] = Field(default=None, ge=0.0, le=8.0)


class RiskDriver(BaseModel):
    feature: str
    impact: float


class PatientRiskResponse(BaseModel):
    risk_probability: float
    risk_tier: str
    clinical_action: str
    sdoh_disadvantage_score: float
    top_risk_drivers: List[RiskDriver]


@lru_cache(maxsize=1)
def _load_model_bundle(model_path: str = str(DEFAULT_MODEL_PATH)) -> dict:
    p = Path(model_path)
    if not p.exists():
        raise FileNotFoundError(
            f"CDS model artifact not found at {p}. Run `python src/pipeline.py` first."
        )
    return joblib.load(p)


def assign_risk_tier(prob: float) -> tuple[str, str]:
    if prob < 0.15:
        return "Low", "Standard 3-5 year screening interval; general health promotion."
    if prob < 0.30:
        return "Moderate", "Annual screening; lifestyle counselling & SDOH food/housing check."
    if prob < 0.50:
        return "High", "Biennial/Annual HbA1c testing; weight management & dietary referral."
    return (
        "Very High",
        "Immediate HbA1c clinical review; Diabetes Prevention Programme (DPP) & social worker referral.",
    )


def _age_to_group(age: float) -> float:
    bins = [25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75, 80]
    return float(np.digitize([age], bins=bins)[0] + 1)


def _compute_sdoh_score(payload: dict) -> float:
    inc = float(payload.get("income", 5.0))
    edu = float(payload.get("education", 4.0))
    fi = float(payload.get("food_insecurity", 0.0))
    cb = float(payload.get("cant_pay_bills", 0.0))
    inc_rev = (11.0 - inc) / 10.0
    edu_rev = (6.0 - edu) / 5.0
    return round(0.35 * inc_rev + 0.25 * edu_rev + 0.20 * fi + 0.20 * cb, 3)


def _build_feature_row(payload: dict, bundle: dict) -> tuple[pd.DataFrame, float]:
    features: list[str] = bundle["features"]
    medians: Dict[str, float] = bundle["feature_medians"]

    row = {feat: float(medians[feat]) for feat in features}
    for k, v in payload.items():
        if k in row and v is not None:
            row[k] = float(v)

    # Resolve age_cont / age_mid / age_group
    if payload.get("age_cont") is not None:
        row["age_cont"] = float(payload["age_cont"])
    elif payload.get("age_mid") is not None:
        row["age_cont"] = float(payload["age_mid"])

    if payload.get("age_group") is None:
        row["age_group"] = _age_to_group(row["age_cont"])

    # Resolve BMI category
    row["bmi_cat"] = float(np.digitize([row["bmi"]], bins=[18.5, 25.0, 30.0, 35.0], right=True)[0])

    # Resolve comorbidity count
    comorb_cols = [
        "heart_attack",
        "coronary_heart_disease",
        "stroke",
        "kidney_disease",
        "arthritis",
        "copd",
        "asthma",
        "depression",
    ]
    if payload.get("comorbidity_count") is not None:
        row["comorbidity_count"] = float(payload["comorbidity_count"])
    else:
        row["comorbidity_count"] = float(sum(row[c] for c in comorb_cols))

    # Resolve SDOH, access, lifestyle scores
    sdoh = _compute_sdoh_score(
        {
            "income": row["income"],
            "education": row["education"],
            "food_insecurity": row["food_insecurity"],
            "cant_pay_bills": row["cant_pay_bills"],
        }
    )
    row["sdoh_score"] = sdoh
    row["access_score"] = (
        0.40 * row["health_coverage"]
        + 0.35 * (1.0 - row["cost_barrier"])
        + 0.25 * row["personal_doctor"]
    )
    row["lifestyle_risk"] = (
        0.40 * row["physical_inactivity"]
        + 0.35 * row["smoking_history"]
        + 0.25 * (1.0 - row["alcohol_use"])
    )

    # Interactions
    row["age_x_bmi"] = row["age_cont"] * row["bmi"] / 1000.0
    row["bmi_x_sdoh"] = row["bmi_cat"] * row["sdoh_score"]
    row["age_x_sdoh"] = row["age_cont"] * row["sdoh_score"] / 100.0

    X = pd.DataFrame([[row[f] for f in features]], columns=features)
    return X, sdoh


def score_patient_profile(profile: dict, bundle: dict | None = None) -> dict:
    """Score a single patient intake dict using the trained LightGBM CDS model & pred_contrib."""
    loaded = bundle if bundle is not None else _load_model_bundle()
    model = loaded["model"]
    features = loaded["features"]

    X, sdoh = _build_feature_row(profile, loaded)
    prob = round(float(model.predict_proba(X)[0, 1]), 4)

    contribs = np.asarray(model.predict(X, pred_contrib=True))[0, : len(features)]
    top_idx = np.argsort(np.abs(contribs))[::-1][:3]
    drivers = [
        {"feature": features[int(i)], "impact": round(float(contribs[int(i)]), 4)}
        for i in top_idx
    ]

    tier, action = assign_risk_tier(prob)
    return PatientRiskResponse(
        risk_probability=prob,
        risk_tier=tier,
        clinical_action=action,
        sdoh_disadvantage_score=sdoh,
        top_risk_drivers=[RiskDriver(**d) for d in drivers],
    ).model_dump()


@app.get("/health")
def health() -> dict:
    bundle = _load_model_bundle()
    return {
        "status": "ok",
        "model_loaded": True,
        "model_version": bundle.get("model_version", "1.0.0"),
        "n_features": len(bundle["features"]),
    }


@app.post("/score", response_model=PatientRiskResponse)
def score_patient(intake: PatientIntake) -> PatientRiskResponse:
    result = score_patient_profile(intake.model_dump())
    return PatientRiskResponse(**result)
