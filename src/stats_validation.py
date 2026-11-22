"""
Statistical Validation & Hypothesis Testing Suite
Implements Welch's t-test (BMI), Chi-square & Crude Odds Ratios (Comorbidities),
Survey-Weighted (_LLCPWT) Prevalence CIs (Kish effective N), Survey-Weighted
Comorbidity Odds Ratios, and Subgroup Fairness Audit.
"""
import numpy as np
import pandas as pd
from scipy import stats


def welch_bmi_test(df: pd.DataFrame) -> dict:
    d1 = df.loc[df["target_diabetes"] == 1, "bmi"].dropna()
    d0 = df.loc[df["target_diabetes"] == 0, "bmi"].dropna()
    t_stat, p_val = stats.ttest_ind(d1, d0, equal_var=False)
    return {
        "diabetic_mean_bmi": round(float(d1.mean()), 2),
        "non_diabetic_mean_bmi": round(float(d0.mean()), 2),
        "mean_diff": round(float(d1.mean() - d0.mean()), 2),
        "t_stat": round(float(t_stat), 2),
        "p_value": float(p_val),
    }


def comorbidity_chi2_odds(df: pd.DataFrame, cols: list) -> pd.DataFrame:
    rows = []
    for col in cols:
        ct = pd.crosstab(df["target_diabetes"], df[col])
        chi2, p_val, _, _ = stats.chi2_contingency(ct)
        a, b = ct.loc[1, 1], ct.loc[1, 0]
        c, d = ct.loc[0, 1], ct.loc[0, 0]
        odds_ratio = (a * d) / max(b * c, 1)
        rows.append({
            "condition": col,
            "diabetic_pct": round(100.0 * a / (a + b), 1),
            "non_diabetic_pct": round(100.0 * c / (c + d), 1),
            "odds_ratio": round(float(odds_ratio), 2),
            "chi2": round(float(chi2), 1),
            "p_value": float(p_val),
        })
    return pd.DataFrame(rows).sort_values("odds_ratio", ascending=False)


def weighted_prevalence_ci(y, w, alpha: float = 0.05) -> dict:
    """Compute survey-weighted prevalence percentage and 95% CI using Kish effective sample size."""
    y_arr = np.asarray(pd.to_numeric(y, errors="coerce"), dtype=float)
    w_arr = np.asarray(pd.to_numeric(w, errors="coerce"), dtype=float)
    mask = (~np.isnan(y_arr)) & (~np.isnan(w_arr)) & (w_arr > 0)
    y_m = y_arr[mask]
    w_m = w_arr[mask]
    if len(y_m) == 0:
        raise ValueError("No valid observations with positive weights.")

    w_sum = float(np.sum(w_m))
    p = float(np.sum(y_m * w_m) / w_sum)
    n_eff = float((w_sum ** 2) / np.sum(w_m ** 2))
    se = float(np.sqrt(max(p * (1.0 - p), 0.0) / max(n_eff, 1.0)))
    z = float(stats.norm.ppf(1.0 - alpha / 2.0))
    ci_low = max(0.0, p - z * se)
    ci_high = min(1.0, p + z * se)
    return {
        "prevalence_pct": round(100.0 * p, 2),
        "ci_95_low_pct": round(100.0 * ci_low, 2),
        "ci_95_high_pct": round(100.0 * ci_high, 2),
        "n": int(len(y_m)),
        "n_eff": round(n_eff, 1),
    }


def weighted_comorbidity_odds(
    df: pd.DataFrame, cols: list, weight_col: str = "survey_weight"
) -> pd.DataFrame:
    """Compute _LLCPWT survey-weighted comorbidity prevalence and crude weighted odds ratios."""
    rows = []
    for col in cols:
        sub = df[["target_diabetes", col, weight_col]].dropna()
        sub = sub[sub[weight_col] > 0]
        d1 = sub[sub["target_diabetes"] == 1]
        d0 = sub[sub["target_diabetes"] == 0]
        p1 = float(np.sum(d1[col] * d1[weight_col]) / np.sum(d1[weight_col]))
        p0 = float(np.sum(d0[col] * d0[weight_col]) / np.sum(d0[weight_col]))
        odds1 = p1 / max(1.0 - p1, 1e-12)
        odds0 = p0 / max(1.0 - p0, 1e-12)
        or_w = odds1 / max(odds0, 1e-12)

        ct = pd.crosstab(sub["target_diabetes"], sub[col])
        _, p_val, _, _ = stats.chi2_contingency(ct)

        label = "COPD" if col == "copd" else col.replace("_", " ").title()
        rows.append({
            "condition": label,
            "col": col,
            "diabetic_weighted_pct": round(100.0 * p1, 1),
            "nondiab_weighted_pct": round(100.0 * p0, 1),
            "weighted_odds_ratio": round(float(or_w), 2),
            "p_value": float(p_val),
        })
    return pd.DataFrame(rows).sort_values("weighted_odds_ratio", ascending=False).reset_index(drop=True)


def subgroup_fairness_audit(df: pd.DataFrame, group_col: str = "race_label", threshold: float = 0.50) -> pd.DataFrame:
    """Audit recall, false positive rate, and mean predicted risk across demographic subgroups."""
    rows = []
    for grp, gdf in df.groupby(group_col):
        if len(gdf) < 50:
            continue
        y_true = gdf["target_diabetes"].values
        y_prob = gdf["predicted_risk_score"].values
        y_pred = (y_prob >= threshold).astype(int)
        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        rows.append({
            group_col: grp,
            "n": len(gdf),
            "prevalence_pct": round(100.0 * y_true.mean(), 1),
            "mean_risk": round(float(y_prob.mean()), 3),
            "recall": round(tp / max(tp + fn, 1), 3),
            "fpr": round(fp / max(fp + tn, 1), 3),
        })
    return pd.DataFrame(rows).sort_values("mean_risk", ascending=False)
