# Data Dictionary & Star Schema — Official CDC BRFSS 2024 Risk Stratification

## 1. Relational SQLite Schema (`data/brfss_diabetes_sdoh.db`)
All 441,934 valid binary-outcome respondents from the official CDC BRFSS 2024 release (`LLCP2024.XPT`, 457,670 raw respondents, 301 variables) are stored across 5 core tables plus 2 reference tables, with official CDC raking survey weights (`_LLCPWT` as `survey_weight`) embedded in `dim_respondents` for population-representative SQL and BI aggregation.

| Table | Grain | Key Columns | Purpose |
| :--- | :--- | :--- | :--- |
| `dim_respondents` | 1 row / respondent (`441,934` rows) | `respondent_id`, `age_group`, `age_cont`, `sex`, `race_ethnicity`, `race_label`, `target_diabetes`, `survey_weight` (`_LLCPWT`) | Core demographic dimension, CDC survey weight, and binary diabetes target |
| `fact_sdoh_profile` | 1 row / respondent (`441,934` rows) | `respondent_id`, `income`, `income_label`, `income_bracket`, `education`, `education_label`, `education_bracket`, `employment`, `food_insecurity`, `cant_pay_bills`, `utility_threat`, `transport_barrier`, `food_stamps`, `sdoh_score` | Multi-dimensional socioeconomic determinants and SDOH composite |
| `fact_clinical_comorbidities` | 1 row / respondent (`441,934` rows) | `respondent_id`, `bmi`, `bmi_cat`, `general_health`, `phys_health_days`, `mental_health_days`, 8 genuine 2024 core chronic disease flags (`heart_attack`, `coronary_heart_disease`, `stroke`, `kidney_disease`, `arthritis`, `copd`, `asthma`, `depression`), `comorbidity_count` | Clinical burden and physical/mental health days |
| `fact_lifestyle_access` | 1 row / respondent (`441,934` rows) | `respondent_id`, `health_coverage`, `cost_barrier`, `personal_doctor`, `last_checkup`, `access_score`, `physical_inactivity`, `smoking_history`, `alcohol_use`, `lifestyle_risk` | Healthcare access and behavioral risk factors |
| `fact_risk_predictions` | 1 row / respondent (`441,934` rows) | `respondent_id`, `age_x_bmi`, `bmi_x_sdoh`, `age_x_sdoh`, `predicted_risk_score`, `risk_tier`, `split` | Engineered interactions, HistGradBoost risk scores, triage tiers, and stratified `train`/`test` split |
| `ref_model_benchmarks` | 5 models | `model`, `roc_auc`, `weighted_roc_auc`, `avg_prec`, `bal_acc`, `f1_diab`, `precision`, `recall`, `accuracy`, `train_sec`, `test_sec` | BRFSS 2024 test-set (`n = 88,387`) model leaderboard |
| `ref_ablation_study` | 4 variants | `variant`, `n_features`, `roc_auc`, `avg_prec`, `bal_acc`, `f1`, `delta_auc` | LightGBM SDOH vs. Clinical-Only ablation study |

## 2. BRFSS 2024 Codebook & Sentinel Code Cleaning
- **Sentinel Codes:** All CDC BRFSS non-response sentinel codes (`7, 9, 77, 99, 777, 999, 7777, 9999`) are recoded to `NaN`. Special zero-day codes (`PHYSHLTH == 88`, `MENTHLTH == 88`, `ALCDAY4 == 888`) are recoded to `0`; `_AGEG5YR == 14` (Don't know / Refused) is recoded to `NaN`.
- **2024 Schema Changes:** `PRIMINS2` / `_HLTHPL2` track health insurance coverage in 2024. Odd-year rotating modules (`BPHIGH6`, `TOLDHI3`, `SLEPTIM1`) are absent from the 2024 core instrument and are intentionally excluded rather than imputed or fabricated.
- **Survey Weights (`_LLCPWT`):** Stored as `survey_weight` in `dim_respondents` and in `data/brfss_2024_real_clean.parquet`. Weighted prevalence is computed as `SUM(target_diabetes * survey_weight) / SUM(survey_weight)`, reducing headline prevalence from 14.89% (unweighted) to **12.98%** (US adult population-weighted, `-1.91 pp`).

## 3. Engineered Composite Formulas (39 Real 2024 Features)
- **SDOH Disadvantage Score (`sdoh_score`, 0–1)**: Weighted reverse-normalized composite over non-missing components of `income` (0.35), `education` (0.25), `food_insecurity` (0.20), and `cant_pay_bills` (0.20).
- **Healthcare Access Score (`access_score`, 0–1)**: Weighted composite over non-missing components of `health_coverage` (0.40), `1 - cost_barrier` (0.35), and `personal_doctor` (0.25).
- **Lifestyle Risk Score (`lifestyle_risk`, 0–1)**: Weighted composite over non-missing components of `physical_inactivity` (0.40), `smoking_history` (0.35), and `1 - alcohol_use` (0.25).
- **Comorbidity Count (`comorbidity_count`, 0–8)**: Sum of binary flags for the 8 genuine 2024 core chronic conditions: Kidney Disease (`CHCKDNY2`), Coronary Heart Disease (`CVDCRHD4`), Heart Attack (`CVDINFR4`), Stroke (`CVDSTRK3`), Arthritis (`HAVARTH4`), COPD (`CHCCOPD3`), Asthma (`ASTHMA3`), and Depression (`ADDEPEV3`).
- **Interactions**: `age_x_bmi = age_cont * bmi / 1000`, `bmi_x_sdoh = bmi_cat * sdoh_score`, `age_x_sdoh = age_cont * sdoh_score / 100`.
