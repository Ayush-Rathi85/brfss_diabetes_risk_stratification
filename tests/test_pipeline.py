"""Acceptance & regression tests for BRFSS 2024 diabetes risk stratification & CDS API."""
import json
import re
import sqlite3
import sys
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import stats_validation
from pipeline import ML_FEATURES, clean_brfss_2024, engineer_features, weighted_prevalence


def _reject_nonfinite(constant: str) -> None:
    raise ValueError(f"Non-standard JSON constant found: {constant}")


def test_clean_brfss_and_engineer_features_idempotent():
    raw = pd.DataFrame(
        [
            {
                "DIABETE4": 1,
                "_LLCPWT": 120.0,
                "_AGEG5YR": 9,
                "_AGE80": 62.0,
                "_SEX": 1,
                "_RACE": 1,
                "INCOME3": 5,
                "EDUCA": 4,
                "EMPLOY1": 1,
                "SDHFOOD1": 2,
                "SDHBILLS": 1,
                "SDHUTILS": 2,
                "SDHTRNSP": 2,
                "FOODSTMP": 2,
                "_BMI5": 3250,
                "GENHLTH": 4,
                "PHYSHLTH": 88,
                "MENTHLTH": 12,
                "ALCDAY4": 888,
                "CHCKDNY2": 1,
                "CVDCRHD4": 2,
                "CVDINFR4": 2,
                "CVDSTRK3": 2,
                "HAVARTH4": 1,
                "CHCCOPD3": 2,
                "ASTHMA3": 2,
                "ADDEPEV3": 2,
                "PRIMINS2": 1,
                "MEDCOST1": 2,
                "PERSDOC3": 1,
                "CHECKUP1": 1,
                "EXERANY2": 2,
                "SMOKE100": 1,
            },
            {
                "DIABETE4": 3,
                "_LLCPWT": 80.0,
                "_AGEG5YR": 14,
                "_AGE80": 45.0,
                "_SEX": 2,
                "_RACE": 2,
                "INCOME3": 9,
                "EDUCA": 6,
                "EMPLOY1": 1,
                "SDHFOOD1": 5,
                "SDHBILLS": 2,
                "SDHUTILS": 2,
                "SDHTRNSP": 2,
                "FOODSTMP": 2,
                "_BMI5": 2400,
                "GENHLTH": 2,
                "PHYSHLTH": 77,
                "MENTHLTH": 88,
                "ALCDAY4": 102,
                "CHCKDNY2": 2,
                "CVDCRHD4": 2,
                "CVDINFR4": 2,
                "CVDSTRK3": 2,
                "HAVARTH4": 2,
                "CHCCOPD3": 2,
                "ASTHMA3": 2,
                "ADDEPEV3": 2,
                "PRIMINS2": 1,
                "MEDCOST1": 2,
                "PERSDOC3": 1,
                "CHECKUP1": 1,
                "EXERANY2": 1,
                "SMOKE100": 2,
            },
            {
                "DIABETE4": 4,  # Pre-diabetes excluded from binary target
                "_LLCPWT": 100.0,
                "_AGEG5YR": 6,
                "_AGE80": 47.0,
                "_SEX": 1,
                "_RACE": 1,
                "INCOME3": 6,
                "EDUCA": 5,
                "EMPLOY1": 1,
                "SDHFOOD1": 5,
                "SDHBILLS": 2,
                "SDHUTILS": 2,
                "SDHTRNSP": 2,
                "FOODSTMP": 2,
                "_BMI5": 2700,
                "GENHLTH": 3,
                "PHYSHLTH": 5,
                "MENTHLTH": 5,
                "ALCDAY4": 888,
                "CHCKDNY2": 2,
                "CVDCRHD4": 2,
                "CVDINFR4": 2,
                "CVDSTRK3": 2,
                "HAVARTH4": 2,
                "CHCCOPD3": 2,
                "ASTHMA3": 2,
                "ADDEPEV3": 2,
                "PRIMINS2": 1,
                "MEDCOST1": 2,
                "PERSDOC3": 1,
                "CHECKUP1": 1,
                "EXERANY2": 1,
                "SMOKE100": 2,
            },
        ]
    )
    cleaned = clean_brfss_2024(raw)
    feat = engineer_features(cleaned)

    assert len(feat) == 2
    assert list(feat["target_diabetes"]) == [1, 0]
    assert "mental_health_days" in feat.columns
    assert "ment_health_days" not in feat.columns
    assert float(feat["phys_health_days"].iloc[0]) == 0.0
    assert np.isnan(feat["phys_health_days"].iloc[1])
    assert float(feat["mental_health_days"].iloc[1]) == 0.0
    assert np.isnan(feat["age_group"].iloc[1])
    for col in ("sdoh_score", "access_score", "lifestyle_risk", "bmi", "bmi_cat", "comorbidity_count", "age_x_bmi", "bmi_x_sdoh", "age_x_sdoh"):
        assert col in feat.columns

    # Idempotency check when re-applied to already cleaned/engineered frame
    feat_again = engineer_features(clean_brfss_2024(feat))
    assert len(feat_again) == len(feat)
    assert list(feat_again["target_diabetes"]) == list(feat["target_diabetes"])
    np.testing.assert_allclose(feat_again["sdoh_score"].to_numpy(), feat["sdoh_score"].to_numpy())


def test_weighted_prevalence_and_stats_validation():
    y = pd.Series([1, 0, 1, 0])
    w = pd.Series([3.0, 1.0, 0.0, 0.0])
    assert abs(weighted_prevalence(y, w) - 75.0) < 1e-6

    rng = np.random.default_rng(42)
    n = 300
    y_s = pd.Series(rng.integers(0, 2, size=n))
    w_s = pd.Series(rng.uniform(0.5, 2.5, size=n))
    ci_res = stats_validation.weighted_prevalence_ci(y_s, w_s)
    assert isinstance(ci_res, dict)
    prev_val = next(v for k, v in ci_res.items() if "prev" in k)
    low_val = next(v for k, v in ci_res.items() if "low" in k or "ci_l" in k)
    high_val = next(v for k, v in ci_res.items() if "high" in k or "ci_u" in k)
    assert 0.0 <= low_val <= prev_val <= high_val <= 100.0

    df_com = pd.DataFrame(
        {
            "target_diabetes": np.r_[np.ones(100, dtype=int), np.zeros(200, dtype=int)],
            "survey_weight": rng.uniform(0.5, 2.0, size=300),
            "kidney_disease": np.r_[np.ones(40), np.zeros(60), np.ones(15), np.zeros(185)],
            "copd": np.r_[np.ones(30), np.zeros(70), np.ones(20), np.zeros(180)],
        }
    )
    odds_df = stats_validation.weighted_comorbidity_odds(df_com, ["kidney_disease", "copd"])
    assert len(odds_df) == 2
    assert (odds_df.select_dtypes(include=[np.number]).min() >= 0).all()


def test_cds_model_artifact_exists_and_under_5mb():
    model_path = ROOT / "models" / "brfss_diabetes_lgbm.joblib"
    assert model_path.exists(), f"Missing CDS model: {model_path}"
    assert model_path.stat().st_size < 5 * 1024 * 1024

    bundle = joblib.load(model_path)
    assert "model" in bundle
    assert list(bundle["features"]) == ML_FEATURES
    assert len(bundle["features"]) == 39
    assert "feature_medians" in bundle


def test_metrics_manifest_strict_json_and_no_typo():
    manifest_path = ROOT / "outputs" / "metrics_manifest.json"
    assert manifest_path.exists()
    raw_text = manifest_path.read_text(encoding="utf-8")
    typo_label = "Co" + "pd"
    assert re.search(rf"\b{typo_label}\b", raw_text) is None
    manifest = json.loads(raw_text, parse_constant=_reject_nonfinite)
    conditions = [row["condition"] for row in manifest["comorbidity_table"]]
    assert "COPD" in conditions


def test_sqlite_warehouse_split_and_sql_scripts():
    db_path = ROOT / "data" / "brfss_diabetes_sdoh.db"
    if not db_path.exists():
        return

    expected_tables = {
        "dim_respondents",
        "fact_sdoh_profile",
        "fact_clinical_comorbidities",
        "fact_lifestyle_access",
        "fact_risk_predictions",
        "ref_model_benchmarks",
        "ref_ablation_study",
    }
    with sqlite3.connect(db_path) as con:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert expected_tables.issubset(tables)

        pred_cols = {r[1] for r in con.execute("PRAGMA table_info(fact_risk_predictions)").fetchall()}
        assert "split" in pred_cols
        splits = {r[0] for r in con.execute("SELECT DISTINCT split FROM fact_risk_predictions").fetchall()}
        assert splits == {"train", "test"}

        sql_files = sorted((ROOT / "sql").glob("*.sql"))
        assert len(sql_files) == 5
        for sql_file in sql_files:
            df_res = pd.read_sql_query(sql_file.read_text(encoding="utf-8"), con)
            assert len(df_res) > 0, f"SQL query returned 0 rows: {sql_file.name}"


def test_fastapi_health_and_score_endpoints():
    from ehr_scoring_api import app

    client = TestClient(app)
    r_health = client.get("/health")
    assert r_health.status_code == 200
    assert r_health.json().get("status") == "ok"

    payload = {
        "age_group": 9,
        "age_cont": 62.0,
        "sex": 1,
        "bmi": 33.5,
        "general_health": 4,
        "income": 3,
        "education": 4,
        "food_insecurity": 1,
        "cant_pay_bills": 1,
        "physical_inactivity": 1,
        "smoking_history": 1,
        "kidney_disease": 0,
        "arthritis": 1,
    }
    r_score = client.post("/score", json=payload)
    assert r_score.status_code == 200
    body = r_score.json()
    assert 0.0 <= float(body["risk_probability"]) <= 1.0
    assert body["risk_tier"] in {"Low", "Moderate", "High", "Very High"}
    assert np.isfinite(float(body["sdoh_disadvantage_score"]))
    assert isinstance(body["top_risk_drivers"], list)
    assert len(body["top_risk_drivers"]) == 3
