"""Polars-based data cleaning and domain feature engineering.

Builds a clean, typed, school-year panel dataset for Georgia public schools
(2015, 2017, 2020, 2021) combining CRDC allegations, CRDC staffing, CCD school
directory, CCD racial enrollment, Census SAIPE poverty, and CCD district finance.
"""

from __future__ import annotations

import math
from pathlib import Path

import polars as pl

from school_discrimination.config import (
    LOCALE_GROUP_MAP,
    PANEL_PARQUET,
    RACE_CODE_MAP,
    SCHOOL_LEVEL_MAP,
)


def _clean_nonnegative(col: str) -> pl.Expr:
    """Cast a column to Float64 and replace negative NCES/CRDC sentinel codes with null."""
    expr = pl.col(col).cast(pl.Float64, strict=False)
    return pl.when(expr < 0).then(None).otherwise(expr).alias(col)


def compute_diversity_features(enrollment_df: pl.DataFrame) -> pl.DataFrame:
    """Pivot CCD enrollment-by-race into school-year shares and diversity indices."""
    enr = (
        enrollment_df.select(
            pl.col("ncessch").cast(pl.Utf8),
            pl.col("year").cast(pl.Int64),
            pl.col("race").cast(pl.Int64),
            pl.col("enrollment").cast(pl.Float64, strict=False),
        )
        .filter(pl.col("race").is_in(list(RACE_CODE_MAP.keys())))
        .with_columns(
            pl.when(pl.col("enrollment") < 0)
            .then(0.0)
            .otherwise(pl.col("enrollment"))
            .fill_null(0.0)
            .alias("enrollment")
        )
        .group_by(["ncessch", "year", "race"])
        .agg(pl.col("enrollment").sum())
        .with_columns(
            pl.col("race").replace_strict(RACE_CODE_MAP, default="other").alias("race_label")
        )
    )

    pivoted = enr.pivot(
        on="race_label",
        index=["ncessch", "year"],
        values="enrollment",
        aggregate_function="sum",
    )

    for c in RACE_CODE_MAP.values():
        if c not in pivoted.columns:
            pivoted = pivoted.with_columns(pl.lit(0.0).alias(c))
    race_cols = list(RACE_CODE_MAP.values())
    pivoted = pivoted.with_columns(
        pl.col("year").cast(pl.Int64),
        *[pl.col(c).cast(pl.Float64).fill_null(0.0) for c in race_cols],
    )

    pivoted = pivoted.with_columns(
        pl.sum_horizontal(race_cols).alias("race_enrollment_total")
    ).filter(pl.col("race_enrollment_total") > 0)

    # Racial proportions
    share_exprs = [
        (pl.col(c) / pl.col("race_enrollment_total")).alias(f"pct_{c}")
        for c in race_cols
    ]
    pivoted = pivoted.with_columns(share_exprs)

    # Simpson's Diversity Index: 1 - sum(p_i^2) in [0, 1]
    sum_sq = pl.sum_horizontal([pl.col(f"pct_{c}").pow(2) for c in race_cols])

    # Normalized Shannon Entropy: -sum(p_i * ln(p_i)) / ln(K) in [0, 1]
    entropy_terms = [
        pl.when(pl.col(f"pct_{c}") > 0)
        .then(-pl.col(f"pct_{c}") * pl.col(f"pct_{c}").log())
        .otherwise(0.0)
        for c in race_cols
    ]
    max_entropy = math.log(len(race_cols))

    pivoted = pivoted.with_columns(
        (1.0 - sum_sq).clip(0.0, 1.0).alias("simpson_diversity"),
        (pl.sum_horizontal(entropy_terms) / max_entropy).clip(0.0, 1.0).alias("shannon_diversity"),
        (1.0 - pl.col("pct_white")).clip(0.0, 1.0).alias("pct_nonwhite"),
        pl.when(pl.col("pct_white") >= 0.5)
        .then(pl.lit("Majority White"))
        .when(pl.col("pct_black") >= 0.5)
        .then(pl.lit("Majority Black"))
        .when(pl.col("pct_hispanic") >= 0.5)
        .then(pl.lit("Majority Hispanic"))
        .otherwise(pl.lit("No Majority (Diverse)"))
        .alias("majority_group"),
    )

    keep_cols = [
        "ncessch",
        "year",
        "race_enrollment_total",
        *[f"pct_{c}" for c in race_cols],
        "pct_nonwhite",
        "simpson_diversity",
        "shannon_diversity",
        "majority_group",
    ]
    return pivoted.select(keep_cols)


def build_school_panel(
    tables: dict[str, pl.DataFrame],
    output_path: Path | None = PANEL_PARQUET,
) -> pl.DataFrame:
    """Join CRDC, CCD, SAIPE, and Finance tables into a clean school-year panel."""
    # 1. Allegations
    alg_cols = [
        "allegations_harass_race",
        "allegations_harass_sex",
        "allegations_harass_disability",
        "allegations_harass_orientation",
        "allegations_harass_religion",
    ]
    alg = (
        tables["allegations"]
        .select(
            pl.col("ncessch").cast(pl.Utf8),
            pl.col("leaid").cast(pl.Utf8),
            pl.col("year").cast(pl.Int64),
            *[_clean_nonnegative(c) for c in alg_cols],
        )
        .unique(subset=["ncessch", "year"], keep="first")
        .rename(
            {
                "allegations_harass_race": "allegations_race",
                "allegations_harass_sex": "allegations_sex",
                "allegations_harass_disability": "allegations_disability",
                "allegations_harass_orientation": "allegations_orientation",
                "allegations_harass_religion": "allegations_religion",
            }
        )
        .with_columns(
            pl.sum_horizontal(
                [
                    pl.col("allegations_race").fill_null(0.0),
                    pl.col("allegations_sex").fill_null(0.0),
                    pl.col("allegations_disability").fill_null(0.0),
                    pl.col("allegations_orientation").fill_null(0.0),
                    pl.col("allegations_religion").fill_null(0.0),
                ]
            ).alias("allegations_total"),
        )
    )

    # 2. CRDC Teachers & Support/Security Staff
    tch_num_cols = [
        "teachers_fte_crdc",
        "teachers_certified_fte",
        "teachers_uncertified_fte",
        "teachers_first_year_fte",
        "teachers_second_year_fte",
        "teachers_absent_fte",
        "counselors_fte",
        "psychologists_fte",
        "social_workers_fte",
        "nurses_fte",
        "security_guard_fte",
        "law_enforcement_fte",
    ]
    available_tch = [c for c in tch_num_cols if c in tables["teachers"].columns]
    tch = (
        tables["teachers"]
        .select(
            pl.col("ncessch").cast(pl.Utf8),
            pl.col("year").cast(pl.Int64),
            *[_clean_nonnegative(c) for c in available_tch],
        )
        .unique(subset=["ncessch", "year"], keep="first")
    )

    # 3. CCD Directory
    dir_raw = tables["directory"]
    dir_df = (
        dir_raw.select(
            pl.col("ncessch").cast(pl.Utf8),
            pl.col("year").cast(pl.Int64),
            pl.col("school_name").cast(pl.Utf8),
            pl.col("lea_name").cast(pl.Utf8),
            pl.col("city_location").cast(pl.Utf8),
            pl.col("county_code").cast(pl.Utf8),
            pl.col("latitude").cast(pl.Float64, strict=False),
            pl.col("longitude").cast(pl.Float64, strict=False),
            pl.col("urban_centric_locale").cast(pl.Int64, strict=False),
            pl.col("school_level").cast(pl.Int64, strict=False),
            pl.col("charter").cast(pl.Int64, strict=False),
            pl.col("title_i_eligible").cast(pl.Int64, strict=False),
            _clean_nonnegative("enrollment"),
            _clean_nonnegative("teachers_fte"),
            _clean_nonnegative("free_or_reduced_price_lunch"),
        )
        .unique(subset=["ncessch", "year"], keep="first")
        .with_columns(
            (pl.col("urban_centric_locale") // 10)
            .replace_strict(LOCALE_GROUP_MAP, default="Unknown")
            .alias("locale_group"),
            pl.col("school_level")
            .replace_strict(SCHOOL_LEVEL_MAP, default="Other/Combined")
            .alias("school_level_label"),
            pl.when(pl.col("charter") == 1).then(1).otherwise(0).alias("is_charter"),
            pl.when(pl.col("title_i_eligible") == 1).then(1).otherwise(0).alias("is_title_i"),
        )
    )

    # 4. Diversity features from CCD Enrollment by Race
    div_df = compute_diversity_features(tables["enrollment"])

    # 5. Census SAIPE District Child Poverty
    saipe = (
        tables["saipe"]
        .select(
            pl.col("leaid").cast(pl.Utf8),
            pl.col("year").cast(pl.Int64),
            _clean_nonnegative("est_population_5_17_poverty_pct").alias(
                "district_child_poverty_pct"
            ),
            _clean_nonnegative("est_population_total").alias("district_population"),
        )
        .unique(subset=["leaid", "year"], keep="first")
    )

    # 6. CCD District Finance
    fin = (
        tables["finance"]
        .select(
            pl.col("leaid").cast(pl.Utf8),
            pl.col("panel_year").cast(pl.Int64).alias("year"),
            _clean_nonnegative("rev_total"),
            _clean_nonnegative("rev_local_total"),
            _clean_nonnegative("exp_current_elsec_total"),
            _clean_nonnegative("exp_current_instruction_total"),
            _clean_nonnegative("enrollment_fall_responsible"),
        )
        .unique(subset=["leaid", "year"], keep="first")
        .with_columns(
            pl.when(pl.col("enrollment_fall_responsible") > 0)
            .then(pl.col("exp_current_instruction_total") / pl.col("enrollment_fall_responsible"))
            .otherwise(None)
            .alias("per_pupil_instruction_exp"),
            pl.when(pl.col("enrollment_fall_responsible") > 0)
            .then(pl.col("exp_current_elsec_total") / pl.col("enrollment_fall_responsible"))
            .otherwise(None)
            .alias("per_pupil_total_exp"),
            pl.when(pl.col("rev_total") > 0)
            .then(pl.col("rev_local_total") / pl.col("rev_total"))
            .otherwise(None)
            .clip(0.0, 1.0)
            .alias("local_revenue_share"),
        )
        .select(
            "leaid",
            "year",
            "per_pupil_instruction_exp",
            "per_pupil_total_exp",
            "local_revenue_share",
        )
    )

    # Join all sources
    panel = (
        alg.join(dir_df, on=["ncessch", "year"], how="inner")
        .join(tch, on=["ncessch", "year"], how="left")
        .join(div_df, on=["ncessch", "year"], how="left")
        .join(saipe, on=["leaid", "year"], how="left")
        .join(fin, on=["leaid", "year"], how="left")
    )

    # Harmonize enrollment & teacher FTE (prefer CCD enrollment, fall back to race total)
    panel = (
        panel.with_columns(
            pl.coalesce([pl.col("enrollment"), pl.col("race_enrollment_total")]).alias("enrollment_clean"),
            pl.coalesce([pl.col("teachers_fte_crdc"), pl.col("teachers_fte")]).alias("teachers_fte_clean"),
        )
        # Keep operational schools with valid enrollment >= 25 and non-null race allegations
        .filter(
            (pl.col("enrollment_clean") >= 25)
            & pl.col("allegations_race").is_not_null()
        )
        .with_columns(
            # Outcome rates (per 1,000 students) and binary indicators
            (pl.col("allegations_race") > 0).cast(pl.Int8).alias("any_race_allegation"),
            (pl.col("allegations_total") > 0).cast(pl.Int8).alias("any_allegation"),
            (pl.col("allegations_race") / pl.col("enrollment_clean") * 1000.0).alias("race_allegations_per_1k"),
            (pl.col("allegations_total") / pl.col("enrollment_clean") * 1000.0).alias("total_allegations_per_1k"),
            pl.col("enrollment_clean").log1p().alias("log_enrollment"),
            # Staffing ratios
            pl.when(pl.col("teachers_fte_clean") > 0)
            .then((pl.col("enrollment_clean") / pl.col("teachers_fte_clean")).clip(3.0, 50.0))
            .otherwise(None)
            .alias("student_teacher_ratio"),
            pl.when(pl.col("teachers_fte_clean") > 0)
            .then((pl.col("teachers_fte_clean") / pl.col("enrollment_clean")).clip(0.01, 0.35))
            .otherwise(None)
            .alias("teacher_student_ratio"),
            pl.when(pl.col("teachers_fte_clean") > 0)
            .then((pl.col("teachers_certified_fte") / pl.col("teachers_fte_clean")).clip(0.0, 1.0))
            .otherwise(None)
            .alias("pct_certified_teachers"),
            (pl.col("counselors_fte").fill_null(0.0) / pl.col("enrollment_clean") * 1000.0)
            .clip(0.0, 25.0)
            .alias("counselors_per_1k"),
            (
                (
                    pl.col("counselors_fte").fill_null(0.0)
                    + pl.col("psychologists_fte").fill_null(0.0)
                    + pl.col("social_workers_fte").fill_null(0.0)
                )
                / pl.col("enrollment_clean")
                * 1000.0
            )
            .clip(0.0, 35.0)
            .alias("support_staff_per_1k"),
            (
                (
                    pl.col("security_guard_fte").fill_null(0.0)
                    + pl.col("law_enforcement_fte").fill_null(0.0)
                )
                > 0
            )
            .cast(pl.Int8)
            .alias("has_security_or_sro"),
            (
                (
                    pl.col("security_guard_fte").fill_null(0.0)
                    + pl.col("law_enforcement_fte").fill_null(0.0)
                )
                / pl.col("enrollment_clean")
                * 1000.0
            )
            .clip(0.0, 20.0)
            .alias("security_staff_per_1k"),
            # Socioeconomic proxy: school FRPL share when available
            pl.when(pl.col("free_or_reduced_price_lunch").is_not_null())
            .then((pl.col("free_or_reduced_price_lunch") / pl.col("enrollment_clean")).clip(0.0, 1.0))
            .otherwise(None)
            .alias("frpl_pct"),
        )
        .sort(["year", "leaid", "ncessch"])
    )

    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        panel.write_parquet(output_path)

    return panel
