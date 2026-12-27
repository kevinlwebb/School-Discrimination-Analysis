"""Leak-free machine learning pipeline and SHAP explainability.

Addresses the failure modes of the original 2019 linear model (R2 = -1.51e24):
1. Removes post-incident target leakage (harassed/disciplined student counts).
2. Uses StratifiedGroupKFold grouped by district (leaid) to prevent spatial/policy leakage.
3. Frames the zero-inflated count problem properly as:
   - Stage 1 (Classification): Predicting P(allegations > 0) with ROC-AUC, PR-AUC, Brier score.
   - Stage 2 (Count/Rate): Tweedie/Poisson LightGBM evaluated with Spearman rank & MAE.
4. Computes SHAP TreeExplainer values on held-out folds for transparent interpretation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
import shap
from scipy.stats import spearmanr
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    mean_absolute_error,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from school_discrimination.config import RANDOM_SEED

NUMERIC_FEATURES: list[str] = [
    "log_enrollment",
    "simpson_diversity",
    "shannon_diversity",
    "pct_white",
    "pct_black",
    "pct_hispanic",
    "pct_asian",
    "student_teacher_ratio",
    "pct_certified_teachers",
    "counselors_per_1k",
    "support_staff_per_1k",
    "security_staff_per_1k",
    "has_security_or_sro",
    "district_child_poverty_pct",
    "per_pupil_instruction_exp",
    "local_revenue_share",
    "is_charter",
    "is_title_i",
    "year",
]

CATEGORICAL_FEATURES: list[str] = [
    "school_level_label",
    "locale_group",
]

# Explicit forbidden post-incident columns to guard against target leakage
FORBIDDEN_LEAKAGE_COLS: set[str] = {
    "allegations_race",
    "allegations_sex",
    "allegations_disability",
    "allegations_orientation",
    "allegations_religion",
    "allegations_total",
    "any_race_allegation",
    "any_allegation",
    "race_allegations_per_1k",
    "total_allegations_per_1k",
}

PRETTY_FEATURE_NAMES: dict[str, str] = {
    "log_enrollment": "School Size (log Enrollment)",
    "simpson_diversity": "Racial Diversity (Simpson Index)",
    "shannon_diversity": "Racial Diversity (Shannon Entropy)",
    "pct_white": "% White Students",
    "pct_black": "% Black Students",
    "pct_hispanic": "% Hispanic Students",
    "pct_asian": "% Asian Students",
    "student_teacher_ratio": "Student-to-Teacher Ratio",
    "pct_certified_teachers": "% Certified Teachers",
    "counselors_per_1k": "Counselors per 1,000 Students",
    "support_staff_per_1k": "Support Staff per 1,000 Students",
    "security_staff_per_1k": "Security/SRO Staff per 1,000",
    "has_security_or_sro": "Has Security / Law Enforcement",
    "district_child_poverty_pct": "District Child Poverty Rate",
    "per_pupil_instruction_exp": "Per-Pupil Instructional Spending",
    "local_revenue_share": "District Local Revenue Share",
    "is_charter": "Charter School",
    "is_title_i": "Title I Eligible",
    "year": "Survey Year",
}


@dataclass
class MLResults:
    """Container for cross-validated model benchmarks and SHAP outputs."""

    target_name: str
    cv_summary: pd.DataFrame
    oof_predictions: pd.DataFrame
    shap_importance: pd.DataFrame
    shap_values: np.ndarray
    shap_X: pd.DataFrame
    tweedie_metrics: dict[str, float]


def _make_preprocessor(scale_numeric: bool = False) -> ColumnTransformer:
    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    num_pipe = Pipeline(num_steps)

    cat_pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("num", num_pipe, NUMERIC_FEATURES),
            ("cat", cat_pipe, CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def _prettify_name(raw: str) -> str:
    if raw in PRETTY_FEATURE_NAMES:
        return PRETTY_FEATURE_NAMES[raw]
    if raw.startswith("school_level_label_"):
        return f"Level: {raw.removeprefix('school_level_label_')}"
    if raw.startswith("locale_group_"):
        return f"Locale: {raw.removeprefix('locale_group_')}"
    return raw


def run_modeling_suite(
    df: pd.DataFrame,
    binary_target: str = "any_race_allegation",
    rate_target: str = "race_allegations_per_1k",
    n_splits: int = 5,
) -> MLResults:
    """Train and evaluate leak-free classifiers & Tweedie regressor with district-grouped CV."""
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    overlap = set(feature_cols) & FORBIDDEN_LEAKAGE_COLS
    if overlap:
        raise ValueError(f"Leakage detected in feature set: {overlap}")

    work = df.dropna(subset=[binary_target, rate_target, "leaid"]).copy().reset_index(drop=True)
    X = work[feature_cols]
    y_bin = work[binary_target].astype(int).to_numpy()
    y_rate = work[rate_target].astype(float).to_numpy()
    groups = work["leaid"].astype(str).to_numpy()

    cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_SEED)

    models: dict[str, Pipeline] = {
        "Logistic Regression (L2)": Pipeline(
            [
                ("prep", _make_preprocessor(scale_numeric=True)),
                (
                    "clf",
                    LogisticRegression(
                        max_iter=1000,
                        C=0.5,
                        class_weight="balanced",
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("prep", _make_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_depth=5,
                        learning_rate=0.05,
                        max_iter=200,
                        min_samples_leaf=30,
                        l2_regularization=1.0,
                        random_state=RANDOM_SEED,
                    ),
                ),
            ]
        ),
        "LightGBM Classifier": Pipeline(
            [
                ("prep", _make_preprocessor(scale_numeric=False)),
                (
                    "clf",
                    lgb.LGBMClassifier(
                        n_estimators=250,
                        learning_rate=0.03,
                        num_leaves=15,
                        min_child_samples=35,
                        subsample=0.8,
                        colsample_bytree=0.8,
                        reg_lambda=2.0,
                        random_state=RANDOM_SEED,
                        verbose=-1,
                    ),
                ),
            ]
        ),
    }

    summary_rows: list[dict[str, Any]] = []
    oof_store = pd.DataFrame(
        {
            "ncessch": work["ncessch"],
            "year": work["year"],
            "leaid": work["leaid"],
            "y_true": y_bin,
            "y_rate": y_rate,
        }
    )

    for name, pipe in models.items():
        oof_prob = np.zeros(len(work), dtype=float)
        fold_aucs, fold_aps, fold_briers = [], [], []

        for train_idx, val_idx in cv.split(X, y_bin, groups):
            pipe.fit(X.iloc[train_idx], y_bin[train_idx])
            probs = pipe.predict_proba(X.iloc[val_idx])[:, 1]
            oof_prob[val_idx] = probs
            fold_aucs.append(roc_auc_score(y_bin[val_idx], probs))
            fold_aps.append(average_precision_score(y_bin[val_idx], probs))
            fold_briers.append(brier_score_loss(y_bin[val_idx], probs))

        oof_store[name] = oof_prob
        summary_rows.append(
            {
                "model": name,
                "roc_auc_mean": float(np.mean(fold_aucs)),
                "roc_auc_std": float(np.std(fold_aucs)),
                "pr_auc_mean": float(np.mean(fold_aps)),
                "pr_auc_std": float(np.std(fold_aps)),
                "brier_mean": float(np.mean(fold_briers)),
                "oof_roc_auc": float(roc_auc_score(y_bin, oof_prob)),
                "oof_pr_auc": float(average_precision_score(y_bin, oof_prob)),
                "base_rate": float(y_bin.mean()),
            }
        )

    cv_summary = pd.DataFrame(summary_rows).sort_values("oof_roc_auc", ascending=False).reset_index(drop=True)

    # Stage 2: Tweedie LightGBM Regressor for zero-inflated continuous rate (per 1,000 students)
    tweedie_pipe = Pipeline(
        [
            ("prep", _make_preprocessor(scale_numeric=False)),
            (
                "reg",
                lgb.LGBMRegressor(
                    objective="tweedie",
                    tweedie_variance_power=1.35,
                    n_estimators=250,
                    learning_rate=0.03,
                    num_leaves=15,
                    min_child_samples=35,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    reg_lambda=2.0,
                    random_state=RANDOM_SEED,
                    verbose=-1,
                ),
            ),
        ]
    )
    oof_rate_pred = np.zeros(len(work), dtype=float)
    for train_idx, val_idx in cv.split(X, y_bin, groups):
        tweedie_pipe.fit(X.iloc[train_idx], y_rate[train_idx])
        oof_rate_pred[val_idx] = tweedie_pipe.predict(X.iloc[val_idx])

    oof_store["tweedie_rate_pred"] = oof_rate_pred
    sp_r, sp_p = spearmanr(y_rate, oof_rate_pred)
    tweedie_metrics = {
        "oof_mae_per_1k": float(mean_absolute_error(y_rate, oof_rate_pred)),
        "oof_spearman_r": float(sp_r),
        "oof_spearman_p": float(sp_p),
        "mean_actual_rate": float(y_rate.mean()),
        "mean_pred_rate": float(oof_rate_pred.mean()),
    }

    # Fit LightGBM Classifier on full dataset for SHAP global & dependence interpretation
    lgb_pipe = models["LightGBM Classifier"]
    lgb_pipe.fit(X, y_bin)
    prep = lgb_pipe.named_steps["prep"]
    clf = lgb_pipe.named_steps["clf"]

    X_trans = prep.transform(X)
    raw_names = list(prep.get_feature_names_out())
    pretty_names = [_prettify_name(n) for n in raw_names]
    X_trans_df = pd.DataFrame(X_trans, columns=pretty_names)

    # Sample up to 2,500 rows for crisp, fast SHAP plotting
    rng = np.random.default_rng(RANDOM_SEED)
    sample_idx = (
        rng.choice(len(X_trans_df), size=min(2500, len(X_trans_df)), replace=False)
        if len(X_trans_df) > 2500
        else np.arange(len(X_trans_df))
    )
    X_shap = X_trans_df.iloc[sample_idx].reset_index(drop=True)

    explainer = shap.TreeExplainer(clf)
    raw_shap = explainer.shap_values(X_shap)
    # LightGBM binary classifier in shap >= 0.45 may return 2D or list of 2 arrays
    shap_vals = raw_shap[1] if isinstance(raw_shap, list) else raw_shap
    if shap_vals.ndim == 3:
        shap_vals = shap_vals[:, :, 1]

    shap_imp = (
        pd.DataFrame(
            {
                "feature": pretty_names,
                "mean_abs_shap": np.abs(shap_vals).mean(axis=0),
                "mean_shap": shap_vals.mean(axis=0),
            }
        )
        .sort_values("mean_abs_shap", ascending=False)
        .reset_index(drop=True)
    )

    return MLResults(
        target_name=binary_target,
        cv_summary=cv_summary,
        oof_predictions=oof_store,
        shap_importance=shap_imp,
        shap_values=shap_vals,
        shap_X=X_shap,
        tweedie_metrics=tweedie_metrics,
    )
