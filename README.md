# Population-Level Chronic Disease Risk Stratification (CDC BRFSS 2024)

**Survey-Weighted (`_LLCPWT`) Epidemiology, Gradient Boosting, SHAP Explainability, SQL Analytics & FastAPI Clinical Decision Support on 457,670 CDC BRFSS 2024 Respondents**

**Author:** Ayush Rathi | M.Sc. Data Science, MAHE | [GitHub](https://github.com/Ayush-Rathi85) | [LinkedIn](https://linkedin.com/in/ayush-rathi04)

---

## Overview

- **Data Provenance:** Built on the CDC Behavioral Risk Factor Surveillance System 2024 release (`LLCP2024.XPT`, 457,670 raw records, 301 variables → **441,934** valid binary diabetes modelling records across 39 2024 core features). Metrics across `outputs/metrics_manifest.json`, SQL scripts, notebooks, dashboard, and presentation deck trace directly to the same pipeline.
- **Complex Survey Weighting (`_LLCPWT`):** Population prevalence estimates, SDOH gradients, comorbidity odds ratios, and multivariate logistic regressions incorporate CDC's official raking weight (`_LLCPWT`). Unweighted BRFSS sample prevalence is **14.89%** (over-representing older adults), whereas survey-weighted US adult prevalence is **12.98%** (95% CI: 12.76%–13.20%, Kish effective $N = 86,418$; a **-1.91 pp** correction).
- **Methodological Choice (Adjusted Odds Ratios vs. Cross-Sectional Survival):** Because BRFSS is cross-sectional, using `age_mid` as a time-to-event proxy in Kaplan-Meier or Cox models does not estimate longitudinal incidence hazard ratios. This project therefore uses **Survey-Weighted Multivariate Logistic Regression Adjusted Odds Ratios (aOR)** with Horvitz-Thompson sandwich standard errors (controlling for age, BMI, and sex).

---

## Key Findings

| Dimension | Result (`LLCP2024.XPT`) | Statistical / Analytical Detail |
| :--- | :--- | :--- |
| **US Diabetes Prevalence** | **12.98% Weighted** (14.89% Unweighted) | $N = 441,934$ binary cohort (`_LLCPWT` raking weights) |
| **Best ML Classifier** | **HistGradBoost** | **ROC-AUC = 0.8231** (**Weighted AUC = 0.8480**), AP = 0.4378, Train = 8.6s |
| **Optuna LightGBM** | 12-trial TPE on 60K subsample | **ROC-AUC = 0.8222** (**Weighted AUC = 0.8464**), Recall = 0.8002 |
| **Income Effect (Weighted aOR)** | **aOR = 0.7743 per SD** | **22.6% lower adjusted odds** (95% CI: 0.7532–0.7959, $p = 4.74 \times 10^{-74}$) |
| **Education Effect (Weighted aOR)** | **aOR = 0.8870 per SD** | **11.3% lower adjusted odds** (95% CI: 0.8625–0.9121, $p = 4.63 \times 10^{-17}$) |
| **Weighted Income Gradient** | **23.87% ($10–15K) → 6.71% (≥$200K)** | **3.56x** survey-weighted disparity |
| **Weighted Education Gradient** | **24.60% (Never Attended) → 9.36% (College Graduate)** | **2.63x** survey-weighted disparity |
| **Top Comorbidities (Weighted OR)** | **Kidney Disease (OR = 5.65)**, **Coronary Heart Disease (OR = 4.62)** | All 8 core 2024 BRFSS chronic conditions ($p < 10^{-200}$) |
| **SDOH Ablation** | Full (0.8233) vs. Clinical-Only (0.8216) | SDOH-Only (0.7609) outperforms Age+BMI (0.7413) by **+0.0196 AUC** |
| **Highest-Risk Intersection** | **Black <HS (0.54)**, **Am. Indian/AN <HS (0.49)** | Survey-weighted mean predicted risk across Race × Education |
| **Screening Reallocation (SQL 05)** | **19.7% US adults newly captured (24.7% diabetic)** | vs. **14.3% de-intensified (USPSTF-only, 3.0% diabetic)** |

---

## Repository Structure

```text
brfss_diabetes_risk_stratification/
├── data/
│   ├── brfss_2024_real_clean.parquet        # Cleaned 441,934-row CDC BRFSS 2024 dataset
│   └── brfss_diabetes_sdoh.db               # 441,934-row 5-core + 2-ref SQLite DB (gitignored >100 MB; built by pipeline)
├── models/
│   └── brfss_diabetes_lgbm.joblib           # Compact LightGBM CDS bundle (<5 MB) for FastAPI scoring
├── sql/
│   ├── 01_sdoh_prevalence_gradients.sql     # Survey-weighted vs. unweighted income gradients (CTEs + window fns)
│   ├── 02_comorbidity_odds_ratios.sql       # Weighted prevalence & crude ORs across all 8 core 2024 conditions
│   ├── 03_risk_tier_stratification.sql      # NTILE(4) SDOH quartile weighted dose-response profiling
│   ├── 04_demographic_intersection_heatmaps.sql # Weighted Race/Ethnicity x Education risk rankings
│   └── 05_screening_reallocation_impact.sql     # Weighted USPSTF vs. SDOH-aware triage reallocation
├── notebooks/
│   ├── 01_EDA_SDOH_and_Weighted_Epidemiology.ipynb # Survey-weighted EDA & multivariate logistic aORs (7 charts)
│   └── 02_ML_Modeling_SHAP_and_Risk_Stratification.ipynb # ML benchmarks, ablation, live LightGBM SHAP & heatmaps
├── bi_pack/
│   ├── powerbi_dax_measures.dax             # 20 survey-weighted (_LLCPWT) Power BI DAX measures
│   ├── tableau_lod_expressions.txt          # 14 survey-weighted Tableau FIXED LOD calculations
│   └── data_dictionary_and_schema.md        # 2024 BRFSS codebook mapping & relational schema
├── src/
│   ├── pipeline.py                          # ETL, feature engineering, SQLite warehouse & CDS model trainer
│   ├── ehr_scoring_api.py                   # FastAPI CDS microservice (/health, /score with pred_contrib drivers)
│   └── stats_validation.py                  # Welch t-test, weighted CIs/ORs, Chi-square & subgroup fairness audit
├── dashboard/
│   └── BRFSS_2024_Diabetes_Risk_Dashboard.html # Interactive dark charcoal & forest-teal dashboard
├── presentation/
│   └── BRFSS_2024_Diabetes_Risk_Stratification_Deck.pptx # 12-slide executive deck
├── outputs/
│   ├── metrics_manifest.json                # Verified metrics manifest
│   └── sql_results/                         # Exported CSV results of all 5 weighted SQL scripts
├── tests/
│   └── test_pipeline.py                     # Pipeline, stats, model bundle & FastAPI TestClient suite
├── Makefile
├── requirements.txt
└── README.md
```

---

## How to Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
2. **Rebuild the SQLite warehouse (`data/brfss_diabetes_sdoh.db`) and CDS model (`models/brfss_diabetes_lgbm.joblib`):**
   ```bash
   make run
   # or: python src/pipeline.py
   ```
3. **Start the FastAPI EHR scoring service:**
   ```bash
   make api
   # or: uvicorn src.ehr_scoring_api:app --host 0.0.0.0 --port 8000
   ```
4. **Run automated tests:**
   ```bash
   make test
   # or: python -m pytest tests -q
   ```

---

## Scope & Limitations

- **Cross-Sectional Survey Design:** BRFSS 2024 captures prevalent rather than incident diabetes, and relies on self-reported chronic conditions and SDOH items (`SDHFOOD1`–`FOODSTMP` have partial module coverage).
- **2024 Core Instrument:** Odd-year rotating modules (`BPHIGH6`, `TOLDHI3`, `SLEPTIM1`) are absent from 2024 core data and are excluded rather than imputed.
- **Database Size:** `data/brfss_diabetes_sdoh.db` (~124 MB) is excluded from git via `.gitignore` and is regenerated deterministically from `data/brfss_2024_real_clean.parquet` via `python src/pipeline.py`.
