-- 01: Survey-Weighted (_LLCPWT) vs. Unweighted SDOH Income Prevalence Gradients
-- Runs on the full real CDC BRFSS 2024 SQLite database using CTEs & window functions.

WITH income_stats AS (
    SELECT
        s.income,
        s.income_label,
        COUNT(*) AS n_respondents,
        ROUND(100.0 * AVG(r.target_diabetes), 2) AS unweighted_prev_pct,
        ROUND(100.0 * SUM(r.survey_weight * r.target_diabetes) / SUM(r.survey_weight), 2) AS weighted_prev_pct,
        ROUND(SUM(r.survey_weight * p.predicted_risk_score) / SUM(r.survey_weight), 3) AS weighted_mean_risk
    FROM dim_respondents r
    JOIN fact_sdoh_profile s ON r.respondent_id = s.respondent_id
    JOIN fact_risk_predictions p ON r.respondent_id = p.respondent_id
    WHERE s.income IS NOT NULL
    GROUP BY s.income, s.income_label
)
SELECT
    *,
    ROUND(weighted_prev_pct / NULLIF(LAST_VALUE(weighted_prev_pct) OVER (
        ORDER BY income ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING
    ), 0), 2) AS weighted_disparity_vs_top
FROM income_stats
ORDER BY income;
