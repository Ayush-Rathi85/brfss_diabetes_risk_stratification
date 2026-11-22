-- 04: Survey-Weighted Race/Ethnicity x Education Risk Intersections

WITH inter AS (
    SELECT
        r.race_label,
        s.education_bracket,
        COUNT(*) AS n_respondents,
        ROUND(SUM(r.survey_weight * p.predicted_risk_score) / SUM(r.survey_weight), 3) AS weighted_mean_risk,
        ROUND(100.0 * SUM(r.survey_weight * r.target_diabetes) / SUM(r.survey_weight), 1) AS weighted_diab_pct,
        ROUND(100.0 * SUM(CASE WHEN p.risk_tier = 'Very High' THEN r.survey_weight ELSE 0 END) / SUM(r.survey_weight), 1) AS weighted_very_high_pct
    FROM dim_respondents r
    JOIN fact_sdoh_profile s ON r.respondent_id = s.respondent_id
    JOIN fact_risk_predictions p ON r.respondent_id = p.respondent_id
    WHERE r.race_label != 'Unknown' AND s.education_bracket != 'Missing'
    GROUP BY r.race_label, s.education_bracket
    HAVING COUNT(*) >= 100
)
SELECT *, DENSE_RANK() OVER (ORDER BY weighted_mean_risk DESC) AS risk_rank
FROM inter
ORDER BY risk_rank
LIMIT 20;
