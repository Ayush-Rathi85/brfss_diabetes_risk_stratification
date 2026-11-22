-- 05: Survey-Weighted USPSTF (Age 35-70 & BMI >= 25) vs. SDOH-Aware Triage Reallocation

WITH flags AS (
    SELECT
        r.respondent_id, r.target_diabetes, r.survey_weight, s.sdoh_score, p.predicted_risk_score,
        CASE WHEN r.age_cont BETWEEN 35 AND 70 AND c.bmi >= 25.0 THEN 1 ELSE 0 END AS uspstf_flag,
        CASE WHEN p.predicted_risk_score >= 0.30 THEN 1 ELSE 0 END AS sdoh_model_flag
    FROM dim_respondents r
    JOIN fact_sdoh_profile s ON r.respondent_id = s.respondent_id
    JOIN fact_clinical_comorbidities c ON r.respondent_id = c.respondent_id
    JOIN fact_risk_predictions p ON r.respondent_id = p.respondent_id
    WHERE r.age_cont IS NOT NULL AND c.bmi IS NOT NULL
),
tot AS (SELECT SUM(survey_weight) AS total_w FROM flags)
SELECT
    CASE
        WHEN uspstf_flag = 1 AND sdoh_model_flag = 1 THEN 'Both Flagged (Consensus Priority)'
        WHEN uspstf_flag = 0 AND sdoh_model_flag = 1 THEN 'Newly Captured by SDOH Model (Missed by USPSTF)'
        WHEN uspstf_flag = 1 AND sdoh_model_flag = 0 THEN 'De-Intensified (Low SDOH Risk, USPSTF Only)'
        ELSE 'Low Risk (Standard 5-Yr Interval)'
    END AS triage_segment,
    COUNT(*) AS n_sample,
    ROUND(100.0 * SUM(survey_weight) / (SELECT total_w FROM tot), 1) AS weighted_us_pop_pct,
    ROUND(100.0 * SUM(survey_weight * target_diabetes) / SUM(survey_weight), 1) AS weighted_diab_pct,
    ROUND(SUM(survey_weight * predicted_risk_score) / SUM(survey_weight), 3) AS weighted_mean_risk
FROM flags
GROUP BY triage_segment
ORDER BY weighted_diab_pct DESC;
