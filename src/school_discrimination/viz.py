"""Publication-grade static (Matplotlib/Seaborn) and interactive (Plotly) visuals."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import seaborn as sns
from sklearn.metrics import roc_curve

from school_discrimination.config import FIGURES_DIR, INTERACTIVE_DIR
from school_discrimination.modeling import MLResults

# Editorial color palette
NAVY = "#1B2A4A"
CRIMSON = "#D64550"
TEAL = "#2A9D8F"
AMBER = "#E9A03B"
SLATE = "#5C6B73"
LIGHT_BG = "#FAFBFC"
GRID_COLOR = "#E2E8F0"


def set_editorial_style() -> None:
    """Configure consistent, publication-grade matplotlib styling."""
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": LIGHT_BG,
            "axes.edgecolor": "#CBD5E1",
            "axes.linewidth": 0.8,
            "grid.color": GRID_COLOR,
            "grid.linewidth": 0.6,
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.titleweight": "bold",
            "axes.titlesize": 13,
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.frameon": True,
            "legend.facecolor": "white",
            "legend.edgecolor": "#E2E8F0",
            "savefig.dpi": 220,
            "savefig.bbox": "tight",
        }
    )


def plot_temporal_trends(df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Figure 1: Multi-year Georgia harassment allegations by civil-rights basis (2015–2021)."""
    set_editorial_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    basis_cols = {
        "allegations_race": ("Race / Color / National Origin", CRIMSON),
        "allegations_sex": ("Sex / Gender", NAVY),
        "allegations_disability": ("Disability", TEAL),
        "allegations_orientation": ("Sexual Orientation", AMBER),
        "allegations_religion": ("Religion", SLATE),
    }

    yearly = (
        df.groupby("year", as_index=False)[list(basis_cols.keys()) + ["enrollment_clean"]]
        .sum()
        .sort_values("year")
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 5.5), gridspec_kw={"wspace": 0.22})
    years_str = yearly["year"].astype(str)

    # Panel A: Stacked bar of total reported allegations
    bottom = np.zeros(len(yearly))
    handles = []
    labels = []
    for col, (label, color) in basis_cols.items():
        vals = yearly[col].to_numpy()
        bar = ax1.bar(years_str, vals, bottom=bottom, label=label, color=color, width=0.56, edgecolor="white", linewidth=0.7)
        handles.append(bar)
        labels.append(label)
        bottom += vals

    for idx, total in enumerate(bottom):
        ax1.text(idx, total + max(bottom) * 0.025, f"{int(total):,}", ha="center", va="bottom", fontweight="bold", fontsize=10, color=NAVY)

    ax1.set_title("A. Total Reported Allegations (All Bases)", pad=10)
    ax1.set_xlabel("CRDC Survey Year")
    ax1.set_ylabel("Reported Allegations (All Public Schools)")
    ax1.set_ylim(0, max(bottom) * 1.18)
    sns.despine(ax=ax1)

    # Panel B: Rate per 10,000 students by basis (normalized for enrollment)
    for col, (label, color) in basis_cols.items():
        rate_10k = yearly[col] / yearly["enrollment_clean"] * 10000.0
        ax2.plot(
            years_str,
            rate_10k,
            marker="o",
            linewidth=2.5 if col == "allegations_race" else 1.9,
            markersize=7,
            label=label,
            color=color,
        )

    ax2.axvline(x="2020", color="#94A3B8", linestyle="--", linewidth=1.2, alpha=0.85)
    ax2.set_ylim(0, ax2.get_ylim()[1] * 1.12)
    ax2.annotate(
        "2020 COVID-19\nremote learning dip",
        xy=("2020", 3.45),
        xytext=(2.15, 5.15),
        fontsize=9,
        color=SLATE,
        ha="left",
        arrowprops={"arrowstyle": "->", "color": SLATE, "lw": 1.1},
    )
    ax2.set_title("B. Enrollment-Normalized Rate (per 10,000 Students)", pad=10)
    ax2.set_xlabel("CRDC Survey Year")
    ax2.set_ylabel("Allegations per 10,000 Enrolled Students")
    sns.despine(ax=ax2)

    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.99),
        ncol=5,
        fontsize=9.2,
        frameon=True,
    )
    fig.suptitle(
        "Georgia Public Schools: Civil Rights Harassment Allegations Across 4 CRDC Waves (2015–2021)",
        fontsize=14,
        fontweight="bold",
        y=1.06,
        color=NAVY,
    )
    out_path = out_dir / "01_temporal_trends_by_basis.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_reporting_paradox(large_districts: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Figure 2: The Reporting Paradox across Georgia's 15 largest school districts."""
    set_editorial_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    plot_df = large_districts.sort_values("race_rate_per_1k", ascending=True).copy()
    plot_df["short_name"] = (
        plot_df["lea_name"]
        .str.replace(" County", "", regex=False)
        .str.replace(" School District", "", regex=False)
        .str.replace(" Schools", "", regex=False)
    )

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 6.2), sharey=True)

    # Panel A: Race allegations per 1,000 students
    colors = [CRIMSON if v >= plot_df["race_rate_per_1k"].median() else TEAL for v in plot_df["race_rate_per_1k"]]
    ax1.barh(plot_df["short_name"], plot_df["race_rate_per_1k"], color=colors, height=0.68, edgecolor="white")
    for idx, val in enumerate(plot_df["race_rate_per_1k"]):
        ax1.text(val + plot_df["race_rate_per_1k"].max() * 0.02, idx, f"{val:.2f}", va="center", fontsize=9, color=NAVY)
    ax1.set_title("A. Race-Based Allegation Rate (per 1,000 Students)")
    ax1.set_xlabel("Cumulative Race Allegations per 1,000 Student-Years")
    ax1.set_xlim(0, plot_df["race_rate_per_1k"].max() * 1.18)
    sns.despine(ax=ax1)

    # Panel B: % of school-years reporting >= 1 race allegation
    pct_rep = plot_df["pct_schools_reporting"] * 100.0
    ax2.barh(plot_df["short_name"], pct_rep, color=NAVY, alpha=0.85, height=0.68, edgecolor="white")
    for idx, (val, raw_cnt) in enumerate(zip(pct_rep, plot_df["total_race_alg"], strict=False)):
        ax2.text(
            val + pct_rep.max() * 0.02,
            idx,
            f"{val:.1f}% ({int(raw_cnt)} total)",
            va="center",
            fontsize=8.8,
            color=NAVY,
        )
    ax2.set_title("B. Share of Schools Reporting ≥1 Race Allegation")
    ax2.set_xlabel("% of School-Years with ≥1 Reported Race Allegation")
    ax2.set_xlim(0, pct_rep.max() * 1.32)
    sns.despine(ax=ax2)

    fig.suptitle(
        "The Reporting Paradox: Huge Variation Across Georgia's 15 Largest School Districts (2015–2021)",
        fontsize=13.5,
        fontweight="bold",
        y=1.01,
        color=NAVY,
    )
    out_path = out_dir / "02_reporting_paradox_districts.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_diversity_and_level(
    df: pd.DataFrame,
    level_summary: pd.DataFrame,
    out_dir: Path = FIGURES_DIR,
) -> Path:
    """Figure 3: School level disparities and racial diversity relationship."""
    set_editorial_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.2, 5.5), gridspec_kw={"wspace": 0.25})

    # Panel A: School Level with 95% bootstrap CIs
    order = ["Elementary", "Middle", "High"]
    lvl = level_summary[level_summary["school_level_label"].isin(order)].copy()
    lvl["school_level_label"] = pd.Categorical(lvl["school_level_label"], categories=order, ordered=True)
    lvl = lvl.sort_values("school_level_label")

    yerr_lo = lvl["mean_rate_per_1k"] - lvl["rate_ci_low"]
    yerr_hi = lvl["rate_ci_high"] - lvl["mean_rate_per_1k"]
    palette = [TEAL, CRIMSON, NAVY]

    bars = ax1.bar(
        lvl["school_level_label"].astype(str),
        lvl["mean_rate_per_1k"],
        yerr=[yerr_lo, yerr_hi],
        capsize=5,
        color=palette,
        width=0.55,
        edgecolor="white",
        error_kw={"ecolor": "#334155", "lw": 1.4},
    )
    for bar, (_, row) in zip(bars, lvl.iterrows(), strict=False):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            row["rate_ci_high"] + 0.03,
            f"{row['mean_rate_per_1k']:.2f} / 1k\n({row['pct_reporting_any']:.1f}% schools)",
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=NAVY,
        )
    ax1.set_title("A. Race Allegation Rate by Level (95% Bootstrap CI)", pad=10)
    ax1.set_ylabel("Mean Race Allegations per 1,000 Students")
    ax1.set_xlabel("School Level")
    ax1.set_ylim(0, lvl["rate_ci_high"].max() * 1.28)
    sns.despine(ax=ax1)

    # Panel B: Binned Simpson's Diversity Index vs. % schools reporting race allegations by level
    sub = df[df["school_level_label"].isin(order)].dropna(subset=["simpson_diversity"]).copy()
    sub["div_bin"] = pd.qcut(sub["simpson_diversity"], q=5, duplicates="drop")
    div_agg = (
        sub.groupby(["div_bin", "school_level_label"], observed=True)
        .agg(
            mid_div=("simpson_diversity", "mean"),
            pct_any=("any_race_allegation", lambda s: s.mean() * 100.0),
        )
        .reset_index()
    )
    for level_name, color in zip(order, palette, strict=False):
        lsub = div_agg[div_agg["school_level_label"] == level_name].sort_values("mid_div")
        ax2.plot(
            lsub["mid_div"],
            lsub["pct_any"],
            marker="o",
            linewidth=2.3,
            markersize=7,
            label=level_name,
            color=color,
        )

    ax2.set_title("B. Reporting Likelihood vs. Racial Diversity (Quintiles)", pad=10)
    ax2.set_xlabel("Simpson's Racial Diversity Index (0 = Homogeneous, 0.75+ = Highly Diverse)")
    ax2.set_ylabel("% of Schools Reporting ≥1 Race Allegation")
    ax2.set_ylim(0, 19.5)
    ax2.legend(title="School Level", loc="center right", bbox_to_anchor=(0.98, 0.62))
    sns.despine(ax=ax2)

    fig.suptitle(
        "Structural Drivers: Middle Schools & Higher Racial Diversity Show Elevated Reported Allegations",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
        color=NAVY,
    )
    out_path = out_dir / "03_diversity_and_level_analysis.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_nb_glm_forest(coef_df: pd.DataFrame, out_dir: Path = FIGURES_DIR) -> Path:
    """Figure 4: Forest plot of Negative Binomial GLM Incidence Rate Ratios (IRRs)."""
    set_editorial_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    label_map = {
        "diversity_10pp": "Racial Diversity (+0.10 Simpson Index)",
        "pct_white_10pp": "% White Enrollment (+10 pp)",
        "student_teacher_ratio": "Student-to-Teacher Ratio (+1 student)",
        "counselors_per_1k": "Counselors per 1,000 Students (+1)",
        "has_security_or_sro": "Has Security / Law Enforcement (Yes)",
        "poverty_10pp": "District Child Poverty (+10 pp)",
        "inst_exp_1k": "Instructional Spending (+$1k/pupil)",
        "is_charter": "Charter School (vs. Traditional)",
        "C(school_level_label, Treatment(reference='Elementary'))[T.Middle]": "Middle School (vs. Elementary)",
        "C(school_level_label, Treatment(reference='Elementary'))[T.High]": "High School (vs. Elementary)",
        "C(locale_group, Treatment(reference='City'))[T.Suburb]": "Suburb Locale (vs. City)",
        "C(locale_group, Treatment(reference='City'))[T.Town]": "Town Locale (vs. City)",
        "C(locale_group, Treatment(reference='City'))[T.Rural]": "Rural Locale (vs. City)",
        "C(year_str, Treatment(reference='2015'))[T.2017]": "Year 2017 (vs. 2015)",
        "C(year_str, Treatment(reference='2015'))[T.2020]": "Year 2020 — COVID (vs. 2015)",
        "C(year_str, Treatment(reference='2015'))[T.2021]": "Year 2021 (vs. 2015)",
    }

    plot_df = coef_df[coef_df["term"] != "Intercept"].copy()
    plot_df["label"] = plot_df["term"].map(label_map).fillna(plot_df["term"])
    plot_df["sig"] = plot_df["p_value"] < 0.05
    plot_df = plot_df.iloc[::-1].reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(10.5, 7.2))
    ax.axvline(1.0, color="#64748B", linestyle="--", linewidth=1.3, zorder=1)

    for idx, row in plot_df.iterrows():
        color = CRIMSON if (row["sig"] and row["irr"] > 1) else (TEAL if row["sig"] else "#94A3B8")
        ax.plot(
            [row["irr_ci_low"], row["irr_ci_high"]],
            [idx, idx],
            color=color,
            linewidth=2.2,
            zorder=2,
        )
        ax.scatter(row["irr"], idx, color=color, s=55, zorder=3)
        sig_star = "*" if row["p_value"] < 0.05 else ""
        ax.text(
            row["irr_ci_high"] * 1.04,
            idx,
            f"{row['irr']:.2f}x{sig_star}",
            va="center",
            fontsize=8.8,
            color=NAVY if row["sig"] else SLATE,
            fontweight="bold" if row["sig"] else "normal",
        )

    ax.set_yticks(range(len(plot_df)))
    ax.set_yticklabels(plot_df["label"])
    ax.set_xscale("log")
    ax.set_xlabel("Incidence Rate Ratio (IRR, log scale) — 95% District-Clustered CI")
    ax.set_title(
        "Multivariate Negative Binomial GLM: Predictors of Race-Based Harassment Allegation Rate\n"
        "(Exposure Offset = log Enrollment; * p < 0.05; Red = Higher Rate, Teal = Lower Rate)",
        fontsize=12,
        color=NAVY,
    )
    ax.set_xlim(max(0.15, plot_df["irr_ci_low"].min() * 0.8), plot_df["irr_ci_high"].max() * 1.38)
    sns.despine(ax=ax)

    out_path = out_dir / "04_nb_glm_forest_plot.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def plot_ml_and_shap(ml_results: MLResults, out_dir: Path = FIGURES_DIR) -> Path:
    """Figure 5: Out-of-fold ROC curves (district-grouped CV) & SHAP feature importance."""
    set_editorial_style()
    out_dir.mkdir(parents=True, exist_ok=True)

    fig, (ax1, ax2) = plt.subplots(
        1, 2, figsize=(15.6, 6.0), gridspec_kw={"wspace": 0.56, "width_ratios": [1.0, 1.15]}
    )

    # Panel A: OOF ROC Curves
    y_true = ml_results.oof_predictions["y_true"].to_numpy()
    model_colors = {
        "LightGBM Classifier": CRIMSON,
        "HistGradientBoosting": NAVY,
        "Logistic Regression (L2)": TEAL,
    }
    for _, row in ml_results.cv_summary.iterrows():
        mname = row["model"]
        probs = ml_results.oof_predictions[mname].to_numpy()
        fpr, tpr, _ = roc_curve(y_true, probs)
        ax1.plot(
            fpr,
            tpr,
            linewidth=2.3,
            color=model_colors.get(mname, SLATE),
            label=f"{mname} (AUC = {row['oof_roc_auc']:.3f})",
        )
    ax1.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.2, label="Random Baseline (0.500)")
    ax1.set_title("A. District-Grouped 5-Fold CV (ROC)", pad=10)
    ax1.set_xlabel("False Positive Rate")
    ax1.set_ylabel("True Positive Rate")
    ax1.legend(loc="lower right", fontsize=9.2)
    sns.despine(ax=ax1)

    # Panel B: Top 12 SHAP mean |SHAP| directional bar chart
    top_shap = ml_results.shap_importance.head(12).copy()
    # Compute correlation between feature value and SHAP value to indicate direction
    dirs = []
    for feat in top_shap["feature"]:
        col_idx = list(ml_results.shap_X.columns).index(feat)
        corr = np.corrcoef(ml_results.shap_X.iloc[:, col_idx], ml_results.shap_values[:, col_idx])[0, 1]
        dirs.append(1 if (not np.isnan(corr) and corr >= 0) else -1)
    top_shap["direction"] = dirs
    top_shap = top_shap.iloc[::-1].reset_index(drop=True)

    bar_colors = [CRIMSON if d > 0 else TEAL for d in top_shap["direction"]]
    ax2.barh(top_shap["feature"], top_shap["mean_abs_shap"], color=bar_colors, height=0.68, edgecolor="white")
    for idx, val in enumerate(top_shap["mean_abs_shap"]):
        ax2.text(val + top_shap["mean_abs_shap"].max() * 0.02, idx, f"{val:.3f}", va="center", fontsize=8.8, color=NAVY)
    ax2.set_title("B. Top 12 LightGBM SHAP Drivers (Red = ↑ Risk, Teal = ↓ Risk)", pad=10)
    ax2.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds of Reporting)")
    ax2.set_xlim(0, top_shap["mean_abs_shap"].max() * 1.22)
    sns.despine(ax=ax2)

    fig.suptitle(
        "Modern Leak-Free Machine Learning: Predicting School-Level Reporting on Unseen Districts",
        fontsize=13.5,
        fontweight="bold",
        y=1.02,
        color=NAVY,
    )
    out_path = out_dir / "05_ml_benchmarks_and_shap.png"
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def create_interactive_georgia_map(df: pd.DataFrame, out_dir: Path = INTERACTIVE_DIR) -> Path:
    """Interactive Plotly map of Georgia public schools (aggregated 2015–2021)."""
    out_dir.mkdir(parents=True, exist_ok=True)

    school_geo = (
        df.dropna(subset=["latitude", "longitude"])
        .groupby(["ncessch", "school_name", "lea_name", "school_level_label", "locale_group"], as_index=False)
        .agg(
            latitude=("latitude", "first"),
            longitude=("longitude", "first"),
            avg_enrollment=("enrollment_clean", "mean"),
            total_enrollment=("enrollment_clean", "sum"),
            total_race_alg=("allegations_race", "sum"),
            total_all_alg=("allegations_total", "sum"),
            simpson_diversity=("simpson_diversity", "mean"),
            student_teacher_ratio=("student_teacher_ratio", "mean"),
        )
    )
    school_geo["race_rate_per_1k"] = (
        school_geo["total_race_alg"] / school_geo["total_enrollment"] * 1000.0
    ).round(2)
    school_geo["simpson_diversity"] = school_geo["simpson_diversity"].round(3)
    school_geo["avg_enrollment"] = school_geo["avg_enrollment"].round(0)

    # Filter to Georgia bounding box to avoid occasional bad NCES coordinates
    school_geo = school_geo[
        school_geo["latitude"].between(30.3, 35.1)
        & school_geo["longitude"].between(-85.7, -80.7)
    ].copy()

    # Cap color scale at 99th percentile for clear visual contrast
    cap = float(np.percentile(school_geo["race_rate_per_1k"], 99)) if len(school_geo) else 5.0
    school_geo["rate_display"] = school_geo["race_rate_per_1k"].clip(upper=max(cap, 1.0))

    fig = px.scatter_map(
        school_geo,
        lat="latitude",
        lon="longitude",
        size="avg_enrollment",
        color="rate_display",
        color_continuous_scale="YlOrRd",
        size_max=16,
        zoom=6.1,
        center={"lat": 32.7, "lon": -83.4},
        hover_name="school_name",
        hover_data={
            "lea_name": True,
            "school_level_label": True,
            "locale_group": True,
            "avg_enrollment": ":.0f",
            "simpson_diversity": ":.3f",
            "total_race_alg": ":.0f",
            "total_all_alg": ":.0f",
            "race_rate_per_1k": ":.2f",
            "rate_display": False,
            "latitude": False,
            "longitude": False,
        },
        labels={
            "lea_name": "District",
            "school_level_label": "Level",
            "locale_group": "Locale",
            "avg_enrollment": "Avg Enrollment",
            "simpson_diversity": "Simpson Diversity",
            "total_race_alg": "Race Allegations (2015–21)",
            "total_all_alg": "All Allegations (2015–21)",
            "race_rate_per_1k": "Race Rate / 1k",
            "rate_display": "Race Rate / 1k",
        },
        title="Georgia Public Schools: Reported Race-Based Harassment Allegations (CRDC 2015–2021)",
    )
    fig.update_layout(
        margin={"r": 10, "t": 45, "l": 10, "b": 10},
        height=720,
    )
    out_path = out_dir / "georgia_schools_allegations_map.html"
    fig.write_html(out_path, include_plotlyjs="cdn")
    return out_path
