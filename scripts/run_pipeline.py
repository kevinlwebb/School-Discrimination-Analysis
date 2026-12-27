#!/usr/bin/env python3
"""End-to-end CLI pipeline for the Georgia School Discrimination Analysis.

Usage:
    python scripts/run_pipeline.py            # Uses cached Parquet if available
    python scripts/run_pipeline.py --fetch    # Refreshes raw data from Urban Institute API
"""

from __future__ import annotations

import argparse
import json
import logging

import polars as pl

from school_discrimination.config import (
    FIGURES_DIR,
    INTERACTIVE_DIR,
    PANEL_PARQUET,
    SUMMARY_JSON,
)
from school_discrimination.data_fetcher import fetch_all_datasets
from school_discrimination.features import build_school_panel
from school_discrimination.modeling import run_modeling_suite
from school_discrimination.stats import (
    compute_reporting_paradox_metrics,
    fit_negative_binomial_glm,
    summarize_by_group,
)
from school_discrimination.viz import (
    create_interactive_georgia_map,
    plot_diversity_and_level,
    plot_ml_and_shap,
    plot_nb_glm_forest,
    plot_reporting_paradox,
    plot_temporal_trends,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("run_pipeline")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Georgia School Discrimination Analysis pipeline.")
    parser.add_argument("--fetch", action="store_true", help="Force re-fetch from Urban Institute API.")
    args = parser.parse_args()

    if args.fetch or not PANEL_PARQUET.exists():
        logger.info("Fetching datasets from Urban Institute Education Data Portal...")
        tables = fetch_all_datasets(force=args.fetch)
        panel_pl = build_school_panel(tables, output_path=PANEL_PARQUET)
    else:
        logger.info("Loading processed panel from %s", PANEL_PARQUET)
        panel_pl = pl.read_parquet(PANEL_PARQUET)

    df = panel_pl.to_pandas()
    logger.info("Panel ready: %d school-year observations across %d unique schools and %d districts.",
                len(df), df["ncessch"].nunique(), df["leaid"].nunique())

    # 1. Subgroup summaries with bootstrap CIs
    by_year = summarize_by_group(df, "year")
    by_level = summarize_by_group(df, "school_level_label")
    by_locale = summarize_by_group(df, "locale_group")
    by_majority = summarize_by_group(df, "majority_group")

    # 2. Reporting paradox & persistence
    paradox = compute_reporting_paradox_metrics(df)

    # 3. Negative Binomial GLM with exposure offset & district-clustered SEs
    logger.info("Fitting Negative Binomial GLM (exposure=log enrollment, clustered by district)...")
    nb_coefs, nb_diag = fit_negative_binomial_glm(df, target_col="allegations_race")

    # 4. Leak-free ML + SHAP explainability
    logger.info("Training leak-free district-grouped CV models + SHAP TreeExplainer...")
    ml_race = run_modeling_suite(df, binary_target="any_race_allegation", rate_target="race_allegations_per_1k")

    # 5. Generate publication-grade visuals & interactive map
    logger.info("Generating static figures and interactive map...")
    fig1 = plot_temporal_trends(df, FIGURES_DIR)
    fig2 = plot_reporting_paradox(paradox["large_districts_table"], FIGURES_DIR)
    fig3 = plot_diversity_and_level(df, by_level.table, FIGURES_DIR)
    fig4 = plot_nb_glm_forest(nb_coefs, FIGURES_DIR)
    fig5 = plot_ml_and_shap(ml_race, FIGURES_DIR)
    map_html = create_interactive_georgia_map(df, INTERACTIVE_DIR)

    # 6. Export structured summary JSON for reproducible reporting
    summary = {
        "panel": {
            "n_school_years": int(len(df)),
            "n_unique_schools": int(df["ncessch"].nunique()),
            "n_unique_districts": int(df["leaid"].nunique()),
            "years": sorted([int(y) for y in df["year"].unique()]),
            "total_race_allegations": float(df["allegations_race"].sum()),
            "total_all_allegations": float(df["allegations_total"].sum()),
            "pct_zero_race_allegations": float((df["allegations_race"] == 0).mean() * 100.0),
            "pct_zero_all_allegations": float((df["allegations_total"] == 0).mean() * 100.0),
        },
        "by_year": by_year.table.to_dict(orient="records"),
        "by_level": {
            "kruskal_stat": by_level.kruskal_stat,
            "kruskal_p": by_level.kruskal_p,
            "table": by_level.table.to_dict(orient="records"),
        },
        "by_locale": {
            "kruskal_stat": by_locale.kruskal_stat,
            "kruskal_p": by_locale.kruskal_p,
            "table": by_locale.table.to_dict(orient="records"),
        },
        "by_majority": {
            "kruskal_stat": by_majority.kruskal_stat,
            "kruskal_p": by_majority.kruskal_p,
            "table": by_majority.table.to_dict(orient="records"),
        },
        "reporting_paradox": {
            "n_districts": paradox["n_districts"],
            "pct_districts_zero_race_alg_all_years": paradox["pct_districts_zero_race_alg_all_years"],
            "top_10pct_districts_share_of_race_alg": paradox["top_10pct_districts_share_of_race_alg"],
            "persistence_2015_to_2017_if_prior": paradox["persistence_2015_to_2017_if_prior"],
            "persistence_2015_to_2017_if_zero": paradox["persistence_2015_to_2017_if_zero"],
            "persistence_relative_risk": paradox["persistence_relative_risk"],
            "large_districts": paradox["large_districts_table"].to_dict(orient="records"),
        },
        "nb_glm": {
            "diagnostics": nb_diag,
            "coefficients": nb_coefs.to_dict(orient="records"),
        },
        "ml_race": {
            "cv_summary": ml_race.cv_summary.to_dict(orient="records"),
            "tweedie_metrics": ml_race.tweedie_metrics,
            "top_shap": ml_race.shap_importance.head(12).to_dict(orient="records"),
        },
        "artifacts": {
            "figures": [str(p.name) for p in [fig1, fig2, fig3, fig4, fig5]],
            "interactive": [str(map_html.name)],
        },
    }

    SUMMARY_JSON.parent.mkdir(parents=True, exist_ok=True)
    SUMMARY_JSON.write_text(json.dumps(summary, indent=2))
    logger.info("Pipeline complete! Summary saved to %s", SUMMARY_JSON)


if __name__ == "__main__":
    main()
