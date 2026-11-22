-- 02: Survey-Weighted (_LLCPWT) Comorbidity Prevalence & Crude Odds Ratios (8 Real 2024 Conditions)

WITH unpivoted AS (
    SELECT r.target_diabetes, r.survey_weight, 'Heart Attack (MI)' AS condition_name, c.heart_attack AS has_cond FROM dim_respondents r JOIN fact_clinical_comorbidities c ON r.respondent_id = c.respondent_id WHERE c.heart_attack IS NOT NULL
    UNION ALL SELECT r.target_diabetes, r.survey_weight, 'Coronary Heart Disease', c.coronary_heart_disease FROM dim_respondents r JOIN fact_clinical_comorbidities c ON r.respondent_id = c.respondent_id WHERE c.coronary_heart_disease IS NOT NULL
    UNION ALL SELECT r.target_diabetes, r.survey_weight, 'Kidney Disease', c.kidney_disease FROM dim_respondents r JOIN fact_clinical_comorbidities c ON r.respondent_id = c.respondent_id WHERE c.kidney_disease IS NOT NULL
    UNION ALL SELECT r.target_diabetes, r.survey_weight, 'Stroke', c.stroke FROM dim_respondents r JOIN fact_clinical_comorbidities c ON r.respondent_id = c.respondent_id WHERE c.stroke IS NOT NULL
    UNION ALL SELECT r.target_diabetes, r.survey_weight, 'COPD', c.copd FROM dim_respondents r JOIN fact_clinical_comorbidities c ON r.respondent_id = c.respondent_id WHERE c.copd IS NOT NULL
    UNION ALL SELECT r.target_diabetes, r.survey_weight, 'Arthritis', c.arthritis FROM dim_respondents r JOIN fact_clinical_comorbidities c ON r.respondent_id = c.respondent_id WHERE c.arthritis IS NOT NULL
    UNION ALL SELECT r.target_diabetes, r.survey_weight, 'Depression', c.depression FROM dim_respondents r JOIN fact_clinical_comorbidities c ON r.respondent_id = c.respondent_id WHERE c.depression IS NOT NULL
    UNION ALL SELECT r.target_diabetes, r.survey_weight, 'Asthma', c.asthma FROM dim_respondents r JOIN fact_clinical_comorbidities c ON r.respondent_id = c.respondent_id WHERE c.asthma IS NOT NULL
),
w_rates AS (
    SELECT
        condition_name,
        SUM(CASE WHEN target_diabetes = 1 THEN survey_weight * has_cond ELSE 0 END) / SUM(CASE WHEN target_diabetes = 1 THEN survey_weight ELSE 0 END) AS p1_w,
        SUM(CASE WHEN target_diabetes = 0 THEN survey_weight * has_cond ELSE 0 END) / SUM(CASE WHEN target_diabetes = 0 THEN survey_weight ELSE 0 END) AS p0_w
    FROM unpivoted
    GROUP BY condition_name
)
SELECT
    condition_name,
    ROUND(100.0 * p1_w, 1) AS weighted_diabetic_pct,
    ROUND(100.0 * p0_w, 1) AS weighted_nondiab_pct,
    ROUND((p1_w / (1.0 - p1_w)) / NULLIF((p0_w / (1.0 - p0_w)), 0), 2) AS weighted_crude_or
FROM w_rates
ORDER BY weighted_crude_or DESC;
