-- 03: Survey-Weighted SDOH Quartile Dose-Response Profiling (NTILE(4))

WITH sdoh_q AS (
    SELECT
        r.respondent_id, r.age_cont, r.target_diabetes, r.survey_weight,
        c.bmi, c.comorbidity_count, s.sdoh_score, p.predicted_risk_score,
        NTILE(4) OVER (ORDER BY s.sdoh_score) AS q_num
    FROM dim_respondents r
    JOIN fact_sdoh_profile s ON r.respondent_id = s.respondent_id
    JOIN fact_clinical_comorbidities c ON r.respondent_id = c.respondent_id
    JOIN fact_risk_predictions p ON r.respondent_id = p.respondent_id
    WHERE s.sdoh_score IS NOT NULL
)
SELECT
    'Q' || q_num AS sdoh_quartile,
    COUNT(*) AS n_records,
    ROUND(MIN(sdoh_score), 2) || '-' || ROUND(MAX(sdoh_score), 2) AS sdoh_range,
    ROUND(SUM(survey_weight * predicted_risk_score) / SUM(survey_weight), 3) AS weighted_mean_risk,
    ROUND(100.0 * SUM(survey_weight * target_diabetes) / SUM(survey_weight), 1) AS weighted_diab_pct,
    ROUND(100.0 * AVG(target_diabetes), 1) AS unweighted_diab_pct,
    ROUND(AVG(bmi), 1) AS mean_bmi,
    ROUND(AVG(age_cont), 1) AS mean_age
FROM sdoh_q
GROUP BY q_num
ORDER BY q_num;
