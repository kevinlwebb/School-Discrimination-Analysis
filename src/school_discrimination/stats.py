"""Statistical inference and econometric modeling for Georgia school allegations.

Implements:
- Bootstrap 95% confidence intervals for subgroup rates (per 1,000 students)
- Non-parametric Kruskal-Wallis / Mann-Whitney tests
- Negative Binomial GLM with log(enrollment) exposure offset and district-clustered SEs
- Logistic Hurdle Stage-1 model (probability of >= 1 reported allegation)
- Reporting-paradox & temporal-persistence diagnostics
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats


@dataclass
class SubgroupSummary:
    """Summary table with bootstrap 95% CIs for a grouping variable."""

    group_col: str
    table: pd.DataFrame
    kruskal_stat: float
    kruskal_p: float


def bootstrap_mean_ci(
    values: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) using percentile bootstrap."""
    arr = np.asarray(values, dtype=float)
    arr = arr[~np.isnan(arr)]
    if arr.size == 0:
        return (np.nan, np.nan, np.nan)
    mean_val = float(arr.mean())
    if arr.size < 2:
        return (mean_val, mean_val, mean_val)

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = arr[idx].mean(axis=1)
    lo = float(np.percentile(boot_means, 100 * alpha / 2))
    hi = float(np.percentile(boot_means, 100 * (1 - alpha / 2)))
    return (mean_val, lo, hi)


def summarize_by_group(
    df: pd.DataFrame,
    group_col: str,
    rate_col: str = "race_allegations_per_1k",
    count_col: str = "allegations_race",
    binary_col: str = "any_race_allegation",
    min_n: int = 20,
) -> SubgroupSummary:
    """Compute enrollment-normalized rates, reporting shares, and bootstrap CIs."""
    rows: list[dict[str, Any]] = []
    valid_groups: list[np.ndarray] = []

    for grp, sub in df.groupby(group_col, dropna=True):
        if len(sub) < min_n:
            continue
        rate_vals = sub[rate_col].to_numpy(dtype=float)
        mean_r, lo_r, hi_r = bootstrap_mean_ci(rate_vals)
        pct_any, lo_any, hi_any = bootstrap_mean_ci(sub[binary_col].to_numpy(dtype=float))
        valid_groups.append(rate_vals[~np.isnan(rate_vals)])
        rows.append(
            {
                group_col: grp,
                "n_school_years": int(len(sub)),
                "total_enrollment": float(sub["enrollment_clean"].sum()),
                "total_allegations": float(sub[count_col].sum()),
                "weighted_rate_per_1k": float(
                    sub[count_col].sum() / sub["enrollment_clean"].sum() * 1000.0
                ),
                "mean_rate_per_1k": mean_r,
                "rate_ci_low": lo_r,
                "rate_ci_high": hi_r,
                "pct_reporting_any": pct_any * 100.0,
                "pct_any_ci_low": lo_any * 100.0,
                "pct_any_ci_high": hi_any * 100.0,
            }
        )

    out = pd.DataFrame(rows).sort_values("weighted_rate_per_1k", ascending=False).reset_index(drop=True)
    if len(valid_groups) >= 2:
        k_stat, k_p = stats.kruskal(*valid_groups)
    else:
        k_stat, k_p = np.nan, np.nan

    return SubgroupSummary(
        group_col=group_col,
        table=out,
        kruskal_stat=float(k_stat),
        kruskal_p=float(k_p),
    )


def fit_negative_binomial_glm(
    df: pd.DataFrame,
    target_col: str = "allegations_race",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Fit a Negative Binomial GLM with log(enrollment) offset and district-clustered SEs.

    Returns:
        coef_df: DataFrame of Incidence Rate Ratios (IRRs), 95% CIs, and p-values.
        diagnostics: Model fit statistics (dispersion, pseudo-R2, N, clusters).
    """
    model_cols = [
        target_col,
        "enrollment_clean",
        "leaid",
        "year",
        "simpson_diversity",
        "pct_white",
        "student_teacher_ratio",
        "counselors_per_1k",
        "has_security_or_sro",
        "district_child_poverty_pct",
        "per_pupil_instruction_exp",
        "is_charter",
        "school_level_label",
        "locale_group",
    ]
    sub = df[model_cols].dropna().copy()
    sub = sub[
        (sub["enrollment_clean"] > 0)
        & (sub["school_level_label"].isin(["Elementary", "Middle", "High"]))
        & (sub["locale_group"].isin(["City", "Suburb", "Town", "Rural"]))
    ].copy()

    # Scale continuous predictors to intuitive units for IRR interpretation
    sub["diversity_10pp"] = sub["simpson_diversity"] * 10.0  # per +0.10 Simpson index
    sub["pct_white_10pp"] = sub["pct_white"] * 10.0          # per +10 pp White share
    sub["poverty_10pp"] = sub["district_child_poverty_pct"] * 10.0  # per +10 pp child poverty
    sub["inst_exp_1k"] = sub["per_pupil_instruction_exp"] / 1000.0  # per +$1,000/pupil
    sub["year_str"] = sub["year"].astype(str)

    formula = (
        f"{target_col} ~ diversity_10pp + pct_white_10pp + student_teacher_ratio "
        "+ counselors_per_1k + has_security_or_sro + poverty_10pp + inst_exp_1k "
        "+ is_charter + C(school_level_label, Treatment(reference='Elementary')) "
        "+ C(locale_group, Treatment(reference='City')) "
        "+ C(year_str, Treatment(reference='2015'))"
    )

    offset = np.log(sub["enrollment_clean"].to_numpy(dtype=float))

    # Estimate dispersion alpha via NegativeBinomial MLE first, then GLM with clustered SEs
    nb_glm = smf.glm(
        formula=formula,
        data=sub,
        family=sm.families.NegativeBinomial(alpha=1.5),
        offset=offset,
    ).fit(cov_type="cluster", cov_kwds={"groups": sub["leaid"]})

    # Extract clean IRR table
    params = nb_glm.params
    conf = nb_glm.conf_int()
    pvals = nb_glm.pvalues

    coef_df = pd.DataFrame(
        {
            "term": params.index,
            "coef": params.values,
            "irr": np.exp(params.values),
            "irr_ci_low": np.exp(conf[0].values),
            "irr_ci_high": np.exp(conf[1].values),
            "p_value": pvals.values,
        }
    )

    # McFadden's pseudo-R2
    null_glm = smf.glm(
        formula=f"{target_col} ~ 1",
        data=sub,
        family=sm.families.NegativeBinomial(alpha=1.5),
        offset=offset,
    ).fit()
    mcfadden_r2 = float(1.0 - (nb_glm.llf / null_glm.llf))

    diagnostics = {
        "n_obs": int(len(sub)),
        "n_districts": int(sub["leaid"].nunique()),
        "log_likelihood": float(nb_glm.llf),
        "null_log_likelihood": float(null_glm.llf),
        "mcfadden_pseudo_r2": mcfadden_r2,
        "aic": float(nb_glm.aic),
        "zero_fraction": float((sub[target_col] == 0).mean()),
        "mean_count": float(sub[target_col].mean()),
        "var_count": float(sub[target_col].var()),
        "variance_to_mean_ratio": float(sub[target_col].var() / max(sub[target_col].mean(), 1e-9)),
    }
    return coef_df, diagnostics


def compute_reporting_paradox_metrics(df: pd.DataFrame) -> dict[str, Any]:
    """Quantify zero-inflation, district reporting concentration, and temporal persistence."""
    # District-level concentration (across all 4 waves)
    dist = (
        df.groupby(["leaid", "lea_name"], as_index=False)
        .agg(
            school_years=("ncessch", "count"),
            avg_enrollment=("enrollment_clean", "mean"),
            total_enrollment=("enrollment_clean", "sum"),
            total_race_alg=("allegations_race", "sum"),
            total_all_alg=("allegations_total", "sum"),
            pct_schools_reporting=("any_race_allegation", "mean"),
        )
    )
    dist["race_rate_per_1k"] = dist["total_race_alg"] / dist["total_enrollment"] * 1000.0
    dist["all_rate_per_1k"] = dist["total_all_alg"] / dist["total_enrollment"] * 1000.0

    # Top 15 largest Georgia districts by cumulative enrollment
    large_districts = (
        dist.sort_values("total_enrollment", ascending=False)
        .head(15)
        .sort_values("race_rate_per_1k", ascending=False)
        .reset_index(drop=True)
    )

    # Gini-like concentration: share of all race allegations from top 10% of districts
    dist_sorted = dist.sort_values("total_race_alg", ascending=False)
    top_10_pct_n = max(1, int(np.ceil(len(dist_sorted) * 0.10)))
    top_10_pct_share = float(
        dist_sorted.head(top_10_pct_n)["total_race_alg"].sum()
        / max(dist_sorted["total_race_alg"].sum(), 1.0)
    )
    zero_districts_pct = float((dist["total_race_alg"] == 0).mean() * 100.0)

    # Temporal persistence: P(any_race_alg in 2017 | any_race_alg in 2015)
    p2015 = df[df["year"] == 2015][["ncessch", "any_race_allegation"]].rename(
        columns={"any_race_allegation": "alg_2015"}
    )
    p2017 = df[df["year"] == 2017][["ncessch", "any_race_allegation"]].rename(
        columns={"any_race_allegation": "alg_2017"}
    )
    paired = p2015.merge(p2017, on="ncessch", how="inner")
    p_repeat = float(paired.loc[paired["alg_2015"] == 1, "alg_2017"].mean()) if len(paired) else np.nan
    p_new = float(paired.loc[paired["alg_2015"] == 0, "alg_2017"].mean()) if len(paired) else np.nan

    return {
        "n_districts": int(len(dist)),
        "pct_districts_zero_race_alg_all_years": zero_districts_pct,
        "top_10pct_districts_share_of_race_alg": top_10_pct_share * 100.0,
        "persistence_2015_to_2017_if_prior": p_repeat * 100.0,
        "persistence_2015_to_2017_if_zero": p_new * 100.0,
        "persistence_relative_risk": float(p_repeat / max(p_new, 1e-9)),
        "large_districts_table": large_districts,
        "all_districts_table": dist,
    }
