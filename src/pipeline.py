"""
Official CDC BRFSS 2024 Data Pipeline, Feature Engineering, SQLite Warehouse & CDS Model Builder.
Ingests real CDC LLCP2024.XPT records with _LLCPWT survey weights and genuine 2024 core variables.
Odd-year rotating modules (BPHIGH6, TOLDHI3, SLEPTIM1) are absent from 2024 core and excluded.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Union

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
OUTPUTS_DIR = ROOT_DIR / "outputs"

SENTINEL_1D = [7, 9]
SENTINEL_2D = [77, 99]
SENTINEL_3D = [777, 999]

VAR_MAP_2024 = {
    "DIABETE4": "diabetes_status",
    "_LLCPWT": "survey_weight",
    "_AGEG5YR": "age_group",
    "_AGE80": "age_cont",
    "_SEX": "sex",
    "_RACE": "race_ethnicity",
    "_RACEGR3": "race_ethnicity",
    "_STATE": "state_fips",
    "INCOME3": "income",
    "EDUCA": "education",
    "EMPLOY1": "employment",
    "SDHFOOD1": "food_insecurity",
    "SDHBILLS": "cant_pay_bills",
    "SDHUTILS": "utility_threat",
    "SDHTRNSP": "transport_barrier",
    "FOODSTMP": "food_stamps",
    "_BMI5": "bmi_raw",
    "GENHLTH": "general_health",
    "PHYSHLTH": "phys_health_days",
    "MENTHLTH": "mental_health_days",
    "CHCKDNY2": "kidney_disease",
    "CVDCRHD4": "coronary_heart_disease",
    "CVDINFR4": "heart_attack",
    "CVDSTRK3": "stroke",
    "HAVARTH4": "arthritis",
    "CHCCOPD3": "copd",
    "ASTHMA3": "asthma",
    "ADDEPEV3": "depression",
    "_HLTHPL2": "health_coverage",
    "PRIMINS2": "primary_insurance",
    "MEDCOST1": "cost_barrier",
    "PERSDOC3": "personal_doctor",
    "CHECKUP1": "last_checkup",
    "EXERANY2": "physical_inactivity",
    "SMOKE100": "smoking_history",
    "ALCDAY4": "alcohol_use",
}

COMORBIDITY_COLS_2024 = [
    "kidney_disease",
    "coronary_heart_disease",
    "heart_attack",
    "stroke",
    "arthritis",
    "copd",
    "asthma",
    "depression",
]

ML_FEATURES = [
    "age_group",
    "age_cont",
    "sex",
    "race_ethnicity",
    "income",
    "education",
    "employment",
    "food_insecurity",
    "cant_pay_bills",
    "utility_threat",
    "transport_barrier",
    "food_stamps",
    "sdoh_score",
    "health_coverage",
    "cost_barrier",
    "personal_doctor",
    "last_checkup",
    "access_score",
    "physical_inactivity",
    "smoking_history",
    "alcohol_use",
    "lifestyle_risk",
    "bmi",
    "bmi_cat",
    "general_health",
    "phys_health_days",
    "mental_health_days",
    "heart_attack",
    "coronary_heart_disease",
    "stroke",
    "kidney_disease",
    "arthritis",
    "copd",
    "asthma",
    "depression",
    "comorbidity_count",
    "age_x_bmi",
    "bmi_x_sdoh",
    "age_x_sdoh",
]

AGE_MID_MAP = {
    1: 21.0,
    2: 27.0,
    3: 32.0,
    4: 37.0,
    5: 42.0,
    6: 47.0,
    7: 52.0,
    8: 57.0,
    9: 62.0,
    10: 67.0,
    11: 72.0,
    12: 77.0,
    13: 82.5,
}

RACE_LABEL_MAP = {
    1: "White",
    2: "Black",
    3: "Am Indian/AN",
    4: "Asian",
    5: "Pacific Isl",
    6: "Other",
    7: "Multiracial",
    8: "Hispanic",
}

INCOME_LABEL_MAP = {
    1: "<$10K",
    2: "$10-15K",
    3: "$15-20K",
    4: "$20-25K",
    5: "$25-35K",
    6: "$35-50K",
    7: "$50-75K",
    8: "$75-100K",
    9: "$100-150K",
    10: "$150-200K",
    11: ">=$200K",
}

EDU_LABEL_MAP = {
    1: "Never Attended",
    2: "Elementary (1-8)",
    3: "Some HS",
    4: "HS Graduate",
    5: "Some College",
    6: "College Graduate",
}


def _weighted_row_composite(df: pd.DataFrame, components: list[tuple[pd.Series, float]]) -> pd.Series:
    """Compute weighted mean across non-missing component Series for each row."""
    num = np.zeros(len(df), dtype=float)
    den = np.zeros(len(df), dtype=float)
    for series, weight in components:
        vals = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        valid = ~np.isnan(vals)
        num[valid] += vals[valid] * weight
        den[valid] += weight
    result = np.full(len(df), np.nan, dtype=float)
    mask = den > 0
    result[mask] = num[mask] / den[mask]
    return pd.Series(result, index=df.index)


def clean_brfss_2024(df: pd.DataFrame) -> pd.DataFrame:
    """Clean official CDC BRFSS 2024 sentinel codes and construct binary diabetes target & core fields.

    Works both on raw CDC LLCP2024.XPT exports and idempotently on already-cleaned Parquet data.
    """
    out = df.copy()

    # 1. Target variable: restrict to confirmed diabetes (1) vs. no diabetes (3) when raw DIABETE4 is present
    if "target_diabetes" not in out.columns and "DIABETE4" in out.columns:
        out = out[out["DIABETE4"].isin([1, 3])].copy()
        out["target_diabetes"] = (out["DIABETE4"] == 1).astype(int)
    elif "target_diabetes" in out.columns:
        out["target_diabetes"] = out["target_diabetes"].astype(int)

    # 2. Survey weights
    if "survey_weight" not in out.columns and "_LLCPWT" in out.columns:
        out["survey_weight"] = pd.to_numeric(out["_LLCPWT"], errors="coerce")

    # 3. Demographics
    if "age_group" not in out.columns and "_AGEG5YR" in out.columns:
        ag = pd.to_numeric(out["_AGEG5YR"], errors="coerce")
        out["age_group"] = ag.where(ag != 14, np.nan)
    elif "age_group" in out.columns:
        out.loc[out["age_group"] == 14, "age_group"] = np.nan

    if "_AGEG5YR" in out.columns:
        out.loc[out["_AGEG5YR"] == 14, "_AGEG5YR"] = np.nan

    if "age_cont" not in out.columns and "_AGE80" in out.columns:
        out["age_cont"] = pd.to_numeric(out["_AGE80"], errors="coerce")

    if "sex" not in out.columns and "_SEX" in out.columns:
        sx = pd.to_numeric(out["_SEX"], errors="coerce")
        out["sex"] = sx.where(sx.isin([1, 2]), np.nan)

    if "race_ethnicity" not in out.columns:
        race_src = "_RACE" if "_RACE" in out.columns else ("_RACEGR3" if "_RACEGR3" in out.columns else None)
        if race_src is not None:
            rc = pd.to_numeric(out[race_src], errors="coerce")
            out["race_ethnicity"] = rc.where(~rc.isin([9, 99]), np.nan)

    # 4. Socioeconomic & SDOH variables
    if "income" not in out.columns and "INCOME3" in out.columns:
        inc = pd.to_numeric(out["INCOME3"], errors="coerce")
        out["income"] = inc.where(~inc.isin(SENTINEL_2D), np.nan)

    if "education" not in out.columns and "EDUCA" in out.columns:
        edu = pd.to_numeric(out["EDUCA"], errors="coerce")
        out["education"] = edu.where(edu != 9, np.nan)

    if "employment" not in out.columns and "EMPLOY1" in out.columns:
        emp = pd.to_numeric(out["EMPLOY1"], errors="coerce")
        out["employment"] = emp.where(emp != 9, np.nan)

    if "food_insecurity" not in out.columns and "SDHFOOD1" in out.columns:
        fi = pd.to_numeric(out["SDHFOOD1"], errors="coerce")
        out["food_insecurity"] = np.where(fi.isin([1, 2, 3]), 1.0, np.where(fi.isin([4, 5]), 0.0, np.nan))

    for raw_col, clean_col in [
        ("SDHBILLS", "cant_pay_bills"),
        ("SDHUTILS", "utility_threat"),
        ("SDHTRNSP", "transport_barrier"),
        ("FOODSTMP", "food_stamps"),
    ]:
        if clean_col not in out.columns and raw_col in out.columns:
            v = pd.to_numeric(out[raw_col], errors="coerce")
            out[clean_col] = np.where(v == 1, 1.0, np.where(v == 2, 0.0, np.nan))

    # 5. General, physical, mental health & BMI
    if "general_health" not in out.columns and "GENHLTH" in out.columns:
        gh = pd.to_numeric(out["GENHLTH"], errors="coerce")
        out["general_health"] = gh.where(~gh.isin(SENTINEL_1D), np.nan)

    for raw_col, clean_col in [("PHYSHLTH", "phys_health_days"), ("MENTHLTH", "mental_health_days")]:
        if clean_col not in out.columns and raw_col in out.columns:
            days = pd.to_numeric(out[raw_col], errors="coerce")
            days = days.where(days != 88, 0.0)
            days = days.where(~days.isin(SENTINEL_2D), np.nan)
            out[clean_col] = days
        elif clean_col in out.columns:
            out.loc[out[clean_col] == 88, clean_col] = 0
            out.loc[out[clean_col].isin(SENTINEL_2D), clean_col] = np.nan

    if "bmi" not in out.columns and "_BMI5" in out.columns:
        b = pd.to_numeric(out["_BMI5"], errors="coerce") / 100.0
        out["bmi"] = b.where((b >= 12.0) & (b < 95.0), np.nan)

    # 6. Eight real 2024 core chronic conditions (1=Yes, 2=No, 7/9=NaN)
    raw_comorb_map = {
        "CHCKDNY2": "kidney_disease",
        "CVDCRHD4": "coronary_heart_disease",
        "CVDINFR4": "heart_attack",
        "CVDSTRK3": "stroke",
        "HAVARTH4": "arthritis",
        "CHCCOPD3": "copd",
        "ASTHMA3": "asthma",
        "ADDEPEV3": "depression",
    }
    for raw_col, clean_col in raw_comorb_map.items():
        if clean_col not in out.columns and raw_col in out.columns:
            v = pd.to_numeric(out[raw_col], errors="coerce")
            out[clean_col] = np.where(v == 1, 1.0, np.where(v == 2, 0.0, np.nan))

    # 7. Healthcare access & lifestyle
    if "health_coverage" not in out.columns:
        if "_HLTHPL2" in out.columns:
            hc = pd.to_numeric(out["_HLTHPL2"], errors="coerce")
            out["health_coverage"] = np.where(hc == 1, 1.0, np.where(hc == 2, 0.0, np.nan))
        elif "PRIMINS2" in out.columns:
            pi = pd.to_numeric(out["PRIMINS2"], errors="coerce")
            out["health_coverage"] = np.where(pi.between(1, 10), 1.0, np.where(pi == 88, 0.0, np.nan))

    if "cost_barrier" not in out.columns and "MEDCOST1" in out.columns:
        cb = pd.to_numeric(out["MEDCOST1"], errors="coerce")
        out["cost_barrier"] = np.where(cb == 1, 1.0, np.where(cb == 2, 0.0, np.nan))

    if "personal_doctor" not in out.columns and "PERSDOC3" in out.columns:
        pd_col = pd.to_numeric(out["PERSDOC3"], errors="coerce")
        out["personal_doctor"] = np.where(pd_col.isin([1, 2]), 1.0, np.where(pd_col == 3, 0.0, np.nan))

    if "last_checkup" not in out.columns and "CHECKUP1" in out.columns:
        ck = pd.to_numeric(out["CHECKUP1"], errors="coerce")
        out["last_checkup"] = ck.where(~ck.isin(SENTINEL_1D), np.nan)

    if "physical_inactivity" not in out.columns and "EXERANY2" in out.columns:
        ex = pd.to_numeric(out["EXERANY2"], errors="coerce")
        out["physical_inactivity"] = np.where(ex == 2, 1.0, np.where(ex == 1, 0.0, np.nan))

    if "smoking_history" not in out.columns and "SMOKE100" in out.columns:
        sm = pd.to_numeric(out["SMOKE100"], errors="coerce")
        out["smoking_history"] = np.where(sm == 1, 1.0, np.where(sm == 2, 0.0, np.nan))

    if "alcohol_use" not in out.columns and "ALCDAY4" in out.columns:
        alc = pd.to_numeric(out["ALCDAY4"], errors="coerce")
        out["alcohol_use"] = np.where(alc == 888, 0.0, np.where(alc.between(101, 299), 1.0, np.nan))
    elif "alcohol_use" in out.columns:
        # Handle raw-style 888 / 777 / 999 if someone passed uncleaned values into alcohol_use
        alc = pd.to_numeric(out["alcohol_use"], errors="coerce")
        has_raw_codes = alc.isin([888, 777, 999]).any() or (alc > 1).any()
        if has_raw_codes:
            out["alcohol_use"] = np.where(alc == 888, 0.0, np.where(alc.between(101, 299), 1.0, np.nan))

    if "respondent_id" not in out.columns:
        out["respondent_id"] = np.arange(len(out), dtype=np.int64)

    return out


def weighted_prevalence(y, w) -> float:
    """Compute official CDC _LLCPWT survey-weighted prevalence percentage."""
    y_arr = np.asarray(pd.to_numeric(y, errors="coerce"), dtype=float)
    w_arr = np.asarray(pd.to_numeric(w, errors="coerce"), dtype=float)
    mask = (~np.isnan(y_arr)) & (~np.isnan(w_arr)) & (w_arr > 0)
    return float(100.0 * np.sum(y_arr[mask] * w_arr[mask]) / np.sum(w_arr[mask]))


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute SDOH, Access, Lifestyle, Comorbidity (8 genuine 2024 conditions), Labels, and Interaction features."""
    out = df.copy()

    if "bmi" not in out.columns and "bmi_raw" in out.columns:
        b = pd.to_numeric(out["bmi_raw"], errors="coerce") / 100.0
        out["bmi"] = b.where((b >= 12.0) & (b < 95.0), np.nan)
    elif "bmi" not in out.columns and "_BMI5" in out.columns:
        b = pd.to_numeric(out["_BMI5"], errors="coerce") / 100.0
        out["bmi"] = b.where((b >= 12.0) & (b < 95.0), np.nan)

    if "bmi" in out.columns and "bmi_cat" not in out.columns:
        bmi_vals = pd.to_numeric(out["bmi"], errors="coerce")
        bmi_cat = np.where(
            bmi_vals.notna(),
            np.digitize(bmi_vals.fillna(0.0), bins=[18.5, 25.0, 30.0, 35.0], right=True).astype(float),
            np.nan,
        )
        out["bmi_cat"] = bmi_cat

    if "age_group" in out.columns and "age_mid" not in out.columns:
        out["age_mid"] = out["age_group"].map(AGE_MID_MAP)

    if "race_ethnicity" in out.columns and "race_label" not in out.columns:
        out["race_label"] = out["race_ethnicity"].map(RACE_LABEL_MAP).fillna("Unknown")

    if "income" in out.columns:
        if "income_label" not in out.columns:
            out["income_label"] = out["income"].map(INCOME_LABEL_MAP).fillna("Missing")
        if "income_bracket" not in out.columns:
            inc = out["income"]
            out["income_bracket"] = np.where(
                inc <= 4,
                "Low (<$25K)",
                np.where(inc <= 7, "Mid ($25-75K)", np.where(inc >= 8, "High (>$75K)", "Missing")),
            )

    if "education" in out.columns:
        if "education_label" not in out.columns:
            out["education_label"] = out["education"].map(EDU_LABEL_MAP).fillna("Missing")
        if "education_bracket" not in out.columns:
            edu = out["education"]
            out["education_bracket"] = np.where(
                edu <= 3,
                "<HS",
                np.where(edu == 4, "HS Grad", np.where(edu >= 5, "College+", "Missing")),
            )

    # Composite SDOH disadvantage score (0-1)
    if "sdoh_score" not in out.columns:
        inc_rev = (11.0 - pd.to_numeric(out.get("income", np.nan), errors="coerce")) / 10.0
        edu_rev = (6.0 - pd.to_numeric(out.get("education", np.nan), errors="coerce")) / 5.0
        fi = pd.to_numeric(out.get("food_insecurity", np.nan), errors="coerce")
        cb = pd.to_numeric(out.get("cant_pay_bills", np.nan), errors="coerce")
        out["sdoh_score"] = _weighted_row_composite(
            out,
            [(inc_rev, 0.35), (edu_rev, 0.25), (fi, 0.20), (cb, 0.20)],
        )

    # Composite Healthcare Access score (0-1)
    if "access_score" not in out.columns:
        hc = pd.to_numeric(out.get("health_coverage", np.nan), errors="coerce")
        no_cb = 1.0 - pd.to_numeric(out.get("cost_barrier", np.nan), errors="coerce")
        pd_col = pd.to_numeric(out.get("personal_doctor", np.nan), errors="coerce")
        out["access_score"] = _weighted_row_composite(
            out,
            [(hc, 0.40), (no_cb, 0.35), (pd_col, 0.25)],
        )

    # Composite Lifestyle Risk score (0-1)
    if "lifestyle_risk" not in out.columns:
        pi = pd.to_numeric(out.get("physical_inactivity", np.nan), errors="coerce")
        sm = pd.to_numeric(out.get("smoking_history", np.nan), errors="coerce")
        no_alc = 1.0 - pd.to_numeric(out.get("alcohol_use", np.nan), errors="coerce")
        out["lifestyle_risk"] = _weighted_row_composite(
            out,
            [(pi, 0.40), (sm, 0.35), (no_alc, 0.25)],
        )

    present_comorbs = [c for c in COMORBIDITY_COLS_2024 if c in out.columns]
    if present_comorbs and "comorbidity_count" not in out.columns:
        out["comorbidity_count"] = out[present_comorbs].sum(axis=1, min_count=1)

    if "age_cont" in out.columns and "bmi" in out.columns and "age_x_bmi" not in out.columns:
        out["age_x_bmi"] = out["age_cont"] * out["bmi"] / 1000.0

    if "sdoh_score" in out.columns:
        if "bmi_cat" in out.columns and "bmi_x_sdoh" not in out.columns:
            out["bmi_x_sdoh"] = out["bmi_cat"] * out["sdoh_score"]
        if "age_cont" in out.columns and "age_x_sdoh" not in out.columns:
            out["age_x_sdoh"] = out["age_cont"] * out["sdoh_score"] / 100.0

    return out


def _assign_risk_tier_vec(probs: np.ndarray) -> np.ndarray:
    return np.where(
        probs < 0.15,
        "Low",
        np.where(probs < 0.30, "Moderate", np.where(probs < 0.50, "High", "Very High")),
    )


def train_and_save_cds_model(
    df_or_path: Union[pd.DataFrame, str, Path] = DATA_DIR / "brfss_2024_real_clean.parquet",
    model_path: Union[str, Path] = MODELS_DIR / "brfss_diabetes_lgbm.joblib",
) -> dict:
    """Train a compact LightGBM CDS model on the 39 BRFSS 2024 features and save (<5 MB) with joblib."""
    if isinstance(df_or_path, (str, Path)):
        df = pd.read_parquet(df_or_path)
    else:
        df = df_or_path

    X = df[ML_FEATURES]
    y = df["target_diabetes"].to_numpy(dtype=int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    model = lgb.LGBMClassifier(
        n_estimators=100,
        max_depth=5,
        num_leaves=23,
        learning_rate=0.05,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
        verbose=-1,
    )
    model.fit(X_train, y_train)

    feature_medians = {col: float(X_train[col].median()) for col in ML_FEATURES}

    bundle = {
        "model": model,
        "features": list(ML_FEATURES),
        "feature_medians": feature_medians,
        "model_version": "1.0.0",
    }

    out_path = Path(model_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, out_path, compress=3)

    size_bytes = out_path.stat().st_size
    if size_bytes >= 5 * 1024 * 1024:
        raise ValueError(f"Saved CDS model exceeds 5 MB limit: {size_bytes / (1024 * 1024):.2f} MB")

    return {
        "model_path": str(out_path),
        "size_bytes": size_bytes,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "n_features": len(ML_FEATURES),
    }


def build_sqlite_warehouse(
    df: pd.DataFrame,
    db_path: Union[str, Path] = DATA_DIR / "brfss_diabetes_sdoh.db",
    benchmarks_df: pd.DataFrame | None = None,
    ablation_df: pd.DataFrame | None = None,
) -> Path:
    """Build the 5-core + 2-reference relational SQLite warehouse with stratified split column."""
    work = df.copy()
    if "respondent_id" not in work.columns:
        work["respondent_id"] = np.arange(len(work), dtype=np.int64)

    # Derive exact stratified 80/20 split matching Notebook 02
    idx = np.arange(len(work))
    train_idx, _ = train_test_split(
        idx, test_size=0.20, stratify=work["target_diabetes"].to_numpy(dtype=int), random_state=42
    )
    split_arr = np.full(len(work), "test", dtype=object)
    split_arr[train_idx] = "train"
    work["split"] = split_arr

    # Preserve existing full-cohort HistGradBoost scores if present; otherwise score with CDS bundle if available
    if "predicted_risk_score" not in work.columns or "risk_tier" not in work.columns:
        default_model = MODELS_DIR / "brfss_diabetes_lgbm.joblib"
        if default_model.exists():
            bundle = joblib.load(default_model)
            probs = bundle["model"].predict_proba(work[bundle["features"]])[:, 1]
            work["predicted_risk_score"] = np.round(probs, 4)
            work["risk_tier"] = _assign_risk_tier_vec(probs)
        else:
            raise ValueError("df lacks 'predicted_risk_score'/'risk_tier' and no saved CDS model exists.")

    dim_respondents = work[
        [
            "respondent_id",
            "age_group",
            "age_cont",
            "sex",
            "race_ethnicity",
            "race_label",
            "target_diabetes",
            "survey_weight",
        ]
    ]
    fact_sdoh_profile = work[
        [
            "respondent_id",
            "income",
            "income_label",
            "income_bracket",
            "education",
            "education_label",
            "education_bracket",
            "employment",
            "food_insecurity",
            "cant_pay_bills",
            "utility_threat",
            "transport_barrier",
            "food_stamps",
            "sdoh_score",
        ]
    ]
    fact_clinical_comorbidities = work[
        [
            "respondent_id",
            "bmi",
            "bmi_cat",
            "general_health",
            "phys_health_days",
            "mental_health_days",
            "heart_attack",
            "coronary_heart_disease",
            "stroke",
            "kidney_disease",
            "arthritis",
            "copd",
            "asthma",
            "depression",
            "comorbidity_count",
        ]
    ]
    fact_lifestyle_access = work[
        [
            "respondent_id",
            "health_coverage",
            "cost_barrier",
            "personal_doctor",
            "last_checkup",
            "access_score",
            "physical_inactivity",
            "smoking_history",
            "alcohol_use",
            "lifestyle_risk",
        ]
    ]
    fact_risk_predictions = work[
        [
            "respondent_id",
            "age_x_bmi",
            "bmi_x_sdoh",
            "age_x_sdoh",
            "predicted_risk_score",
            "risk_tier",
            "split",
        ]
    ]

    manifest_path = OUTPUTS_DIR / "metrics_manifest.json"
    if benchmarks_df is None and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if "model_benchmarks" in manifest:
            benchmarks_df = pd.DataFrame(manifest["model_benchmarks"])
    if ablation_df is None and manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if "ablation_study" in manifest:
            ablation_df = pd.DataFrame(manifest["ablation_study"])

    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    tmp_db = db_file.with_suffix(".db.tmp")
    if tmp_db.exists():
        tmp_db.unlink()

    conn = sqlite3.connect(tmp_db)
    try:
        dim_respondents.to_sql("dim_respondents", conn, if_exists="replace", index=False)
        fact_sdoh_profile.to_sql("fact_sdoh_profile", conn, if_exists="replace", index=False)
        fact_clinical_comorbidities.to_sql(
            "fact_clinical_comorbidities", conn, if_exists="replace", index=False
        )
        fact_lifestyle_access.to_sql("fact_lifestyle_access", conn, if_exists="replace", index=False)
        fact_risk_predictions.to_sql("fact_risk_predictions", conn, if_exists="replace", index=False)

        if benchmarks_df is not None:
            benchmarks_df.to_sql("ref_model_benchmarks", conn, if_exists="replace", index=False)
        if ablation_df is not None:
            ablation_df.to_sql("ref_ablation_study", conn, if_exists="replace", index=False)

        cur = conn.cursor()
        cur.execute("CREATE INDEX IF NOT EXISTS idx_dim_resp_id ON dim_respondents(respondent_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_dim_target ON dim_respondents(target_diabetes)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_sdoh_resp_id ON fact_sdoh_profile(respondent_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_sdoh_income ON fact_sdoh_profile(income)")
        cur.execute(
            "CREATE INDEX IF NOT EXISTS idx_clin_resp_id ON fact_clinical_comorbidities(respondent_id)"
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_life_resp_id ON fact_lifestyle_access(respondent_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_pred_resp_id ON fact_risk_predictions(respondent_id)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_pred_tier ON fact_risk_predictions(risk_tier)")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_pred_split ON fact_risk_predictions(split)")
        conn.commit()
    finally:
        conn.close()

    tmp_db.replace(db_file)
    return db_file


def fix_manifest_and_run_pipeline() -> None:
    """Normalize COPD label in metrics_manifest.json, update SQLite warehouse, and train CDS model."""
    manifest_path = OUTPUTS_DIR / "metrics_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        for row in manifest.get("comorbidity_table", []):
            if str(row.get("condition", "")).lower() == "copd":
                row["condition"] = "COPD"
        manifest_path.write_text(
            json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )

    parquet_path = DATA_DIR / "brfss_2024_real_clean.parquet"
    df = pd.read_parquet(parquet_path)
    df = clean_brfss_2024(df)
    df = engineer_features(df)

    model_info = train_and_save_cds_model(df, MODELS_DIR / "brfss_diabetes_lgbm.joblib")
    db_file = build_sqlite_warehouse(df, DATA_DIR / "brfss_diabetes_sdoh.db")
    print(
        f"CDS model saved: {model_info['model_path']} ({model_info['size_bytes'] / 1024:.1f} KB) | "
        f"SQLite updated: {db_file} ({len(df):,} rows)"
    )


if __name__ == "__main__":
    fix_manifest_and_run_pipeline()
