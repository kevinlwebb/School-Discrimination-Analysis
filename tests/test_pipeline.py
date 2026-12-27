"""Unit and data-quality tests for the Georgia School Discrimination Analysis pipeline."""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from school_discrimination.config import CRDC_YEARS, PANEL_PARQUET
from school_discrimination.features import compute_diversity_features
from school_discrimination.modeling import (
    CATEGORICAL_FEATURES,
    FORBIDDEN_LEAKAGE_COLS,
    NUMERIC_FEATURES,
)
from school_discrimination.stats import bootstrap_mean_ci


def test_no_target_leakage_in_feature_lists() -> None:
    """Ensure no post-incident allegation columns are ever included as ML predictors."""
    all_features = set(NUMERIC_FEATURES) | set(CATEGORICAL_FEATURES)
    assert all_features.isdisjoint(FORBIDDEN_LEAKAGE_COLS)


def test_compute_diversity_features_bounds_and_exact_values() -> None:
    """Verify Simpson & Shannon diversity math on homogeneous and balanced synthetic schools."""
    enr = pl.DataFrame(
        {
            "ncessch": ["S1", "S1", "S2", "S2", "S3", "S3"],
            "year": [2021, 2021, 2021, 2021, 2021, 2021],
            "race": [1, 2, 1, 2, 1, 2],
            "enrollment": [100.0, 0.0, 50.0, 50.0, 80.0, -2.0],
        }
    )
    out = compute_diversity_features(enr).sort("ncessch")

    # S1: 100% White -> diversity = 0.0
    s1 = out.filter(pl.col("ncessch") == "S1").to_dicts()[0]
    assert s1["simpson_diversity"] == pytest.approx(0.0, abs=1e-6)
    assert s1["shannon_diversity"] == pytest.approx(0.0, abs=1e-6)
    assert s1["majority_group"] == "Majority White"

    # S2: 50% White, 50% Black -> Simpson = 1 - (0.25 + 0.25) = 0.50
    s2 = out.filter(pl.col("ncessch") == "S2").to_dicts()[0]
    assert s2["simpson_diversity"] == pytest.approx(0.5, abs=1e-6)
    assert 0.0 < s2["shannon_diversity"] < 1.0

    # S3: Negative sentinel (-2.0) cleaned to 0 -> 100% White
    s3 = out.filter(pl.col("ncessch") == "S3").to_dicts()[0]
    assert s3["pct_white"] == pytest.approx(1.0, abs=1e-6)
    assert s3["pct_black"] == pytest.approx(0.0, abs=1e-6)


def test_bootstrap_mean_ci_ordering_and_nan_handling() -> None:
    """Verify percentile bootstrap returns valid ordered bounds and ignores NaNs."""
    vals = np.array([0.0, 1.0, 2.0, 3.0, 4.0, np.nan, 5.0])
    mean_v, lo, hi = bootstrap_mean_ci(vals, n_boot=500, seed=42)
    assert mean_v == pytest.approx(2.5, abs=1e-6)
    assert lo <= mean_v <= hi


@pytest.mark.skipif(not PANEL_PARQUET.exists(), reason="Processed panel parquet not generated yet")
def test_processed_panel_data_quality_contract() -> None:
    """Validate schema, uniqueness, year coverage, and value bounds on the built panel."""
    panel = pl.read_parquet(PANEL_PARQUET)

    assert panel.height > 8000, "Expected ~9,000 Georgia school-year rows across 4 waves"
    assert panel.select(["ncessch", "year"]).is_unique().all(), "Duplicate (ncessch, year) keys found"

    years_present = set(panel["year"].unique().to_list())
    assert set(CRDC_YEARS).issubset(years_present)

    # No negative sentinel leakage
    assert (panel["allegations_race"] >= 0).all()
    assert (panel["allegations_total"] >= 0).all()
    assert (panel["enrollment_clean"] >= 25).all()
    assert (panel["race_allegations_per_1k"] >= 0).all()

    div = panel["simpson_diversity"].drop_nulls()
    assert (div >= 0.0).all() and (div <= 1.0).all()
