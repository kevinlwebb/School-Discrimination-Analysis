"""Reproducible API client for the Urban Institute Education Data Portal.

Replaces the legacy 2019 Selenium browser scraper with fast, paginated,
retry-safe HTTP requests across all Georgia public schools (2015–2021).
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import httpx
import polars as pl

from school_discrimination.config import (
    CRDC_YEARS,
    GEORGIA_FIPS,
    RAW_DATA_DIR,
    URBAN_API_BASE,
)

logger = logging.getLogger(__name__)


def _fetch_paginated(
    client: httpx.Client,
    endpoint: str,
    params: dict[str, Any] | None = None,
    page_size: int = 10000,
    max_retries: int = 4,
) -> list[dict[str, Any]]:
    """Fetch all pages from an Education Data Portal endpoint with retries."""
    url: str | None = f"{URBAN_API_BASE}/{endpoint.lstrip('/')}"
    query = dict(params or {})
    query.setdefault("limit", page_size)

    rows: list[dict[str, Any]] = []
    page = 0

    while url is not None:
        page += 1
        last_err: Exception | None = None
        for attempt in range(1, max_retries + 1):
            try:
                resp = client.get(url, params=query if page == 1 else None)
                resp.raise_for_status()
                payload = resp.json()
                batch = payload.get("results", [])
                rows.extend(batch)
                url = payload.get("next")
                last_err = None
                break
            except (httpx.HTTPError, ValueError) as exc:
                last_err = exc
                wait = 1.5 * attempt
                logger.warning(
                    "Retry %d/%d for %s (page %d): %s",
                    attempt,
                    max_retries,
                    endpoint,
                    page,
                    exc,
                )
                time.sleep(wait)
        if last_err is not None:
            raise RuntimeError(f"Failed fetching {endpoint} after {max_retries} retries") from last_err

    return rows


def _save_or_load_raw(
    cache_path: Path,
    fetcher: callable,
    force: bool = False,
) -> pl.DataFrame:
    """Load cached raw parquet if available, otherwise fetch and persist."""
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.exists() and not force:
        logger.info("Loading cached %s", cache_path.name)
        return pl.read_parquet(cache_path)

    rows = fetcher()
    if not rows:
        logger.warning("No rows returned for %s", cache_path.name)
        return pl.DataFrame()

    df = pl.DataFrame(rows, infer_schema_length=None)
    df.write_parquet(cache_path)
    logger.info("Saved %d rows -> %s", df.height, cache_path.name)
    return df


def fetch_all_datasets(
    years: tuple[int, ...] = CRDC_YEARS,
    fips: int = GEORGIA_FIPS,
    raw_dir: Path = RAW_DATA_DIR,
    force: bool = False,
) -> dict[str, pl.DataFrame]:
    """Fetch CRDC, CCD Directory, CCD Enrollment, SAIPE, and CCD Finance for Georgia.

    Returns a dictionary of concatenated multi-year Polars DataFrames.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    tables: dict[str, list[pl.DataFrame]] = {
        "allegations": [],
        "teachers": [],
        "directory": [],
        "enrollment": [],
        "saipe": [],
        "finance": [],
    }

    with httpx.Client(
        timeout=httpx.Timeout(45.0, connect=15.0),
        headers={"User-Agent": "SchoolDiscriminationAnalysis/2.0 (Educational Research)"},
        follow_redirects=True,
    ) as client:
        for year in years:
            logger.info("=== Fetching Georgia (FIPS=%d) data for %d ===", fips, year)

            # 1. CRDC Harassment / Bullying Allegations
            df_alg = _save_or_load_raw(
                raw_dir / f"crdc_allegations_{year}.parquet",
                lambda y=year: _fetch_paginated(
                    client,
                    f"schools/crdc/harassment-or-bullying/{y}/allegations/",
                    {"fips": fips},
                ),
                force=force,
            )
            if df_alg.height:
                tables["allegations"].append(df_alg)

            # 2. CRDC Teachers & School Support / Security Staff
            df_tch = _save_or_load_raw(
                raw_dir / f"crdc_teachers_{year}.parquet",
                lambda y=year: _fetch_paginated(
                    client,
                    f"schools/crdc/teachers-staff/{y}/",
                    {"fips": fips},
                ),
                force=force,
            )
            if df_tch.height:
                tables["teachers"].append(df_tch)

            # 3. CCD School Directory (locale, level, charter, Title I, coordinates)
            df_dir = _save_or_load_raw(
                raw_dir / f"ccd_directory_{year}.parquet",
                lambda y=year: _fetch_paginated(
                    client,
                    f"schools/ccd/directory/{y}/",
                    {"fips": fips},
                ),
                force=force,
            )
            if df_dir.height:
                tables["directory"].append(df_dir)

            # 4. CCD School Enrollment by Race (grade=99 is school total)
            df_enr = _save_or_load_raw(
                raw_dir / f"ccd_enrollment_race_{year}.parquet",
                lambda y=year: _fetch_paginated(
                    client,
                    f"schools/ccd/enrollment/{y}/grade-99/race/",
                    {"fips": fips},
                ),
                force=force,
            )
            if df_enr.height:
                tables["enrollment"].append(df_enr)

            # 5. Census SAIPE District Child Poverty
            df_saipe = _save_or_load_raw(
                raw_dir / f"saipe_{year}.parquet",
                lambda y=year: _fetch_paginated(
                    client,
                    f"school-districts/saipe/{y}/",
                    {"fips": fips},
                ),
                force=force,
            )
            if df_saipe.height:
                tables["saipe"].append(df_saipe)

            # 6. CCD District Finance (2021 not yet published; fall back to 2020)
            fin_year = 2020 if year > 2020 else year
            df_fin = _save_or_load_raw(
                raw_dir / f"ccd_finance_{fin_year}.parquet",
                lambda fy=fin_year: _fetch_paginated(
                    client,
                    f"school-districts/ccd/finance/{fy}/",
                    {"fips": fips},
                ),
                force=force,
            )
            if df_fin.height:
                tables["finance"].append(df_fin.with_columns(pl.lit(year).cast(pl.Int64).alias("panel_year")))

    return {
        name: pl.concat(dfs, how="diagonal_relaxed") if dfs else pl.DataFrame()
        for name, dfs in tables.items()
    }
