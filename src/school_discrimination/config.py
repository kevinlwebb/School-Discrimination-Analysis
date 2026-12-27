"""Central configuration for the Georgia School Discrimination Analysis pipeline."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"
INTERACTIVE_DIR = REPORTS_DIR / "interactive"

PANEL_PARQUET = PROCESSED_DATA_DIR / "georgia_schools_panel_2015_2021.parquet"
SUMMARY_JSON = REPORTS_DIR / "analysis_summary.json"

# Urban Institute Education Data Portal API
URBAN_API_BASE = "https://educationdata.urban.org/api/v1"
GEORGIA_FIPS = 13

# CRDC biennial survey years available in the Education Data Portal
CRDC_YEARS: tuple[int, ...] = (2015, 2017, 2020, 2021)

# Negative sentinel codes used by NCES / CRDC / Urban Institute Education Data Portal
# (-1 = Missing/not reported, -2 = Not applicable, -3 = Suppressed, -9 = Missing/unknown)
SENTINEL_CODES: tuple[int, ...] = (-1, -2, -3, -9)

# NCES CCD race/ethnicity codes
RACE_CODE_MAP: dict[int, str] = {
    1: "white",
    2: "black",
    3: "hispanic",
    4: "asian",
    5: "aian",       # American Indian / Alaska Native
    6: "nhpi",       # Native Hawaiian / Pacific Islander
    7: "two_or_more",
}

# NCES CCD school level codes
SCHOOL_LEVEL_MAP: dict[int, str] = {
    1: "Elementary",
    2: "Middle",
    3: "High",
    4: "Other/Combined",
    5: "Secondary",
    6: "Ungraded",
}

# NCES urban-centric locale major group (tens digit of 11-43)
LOCALE_GROUP_MAP: dict[int, str] = {
    1: "City",
    2: "Suburb",
    3: "Town",
    4: "Rural",
}

RANDOM_SEED = 42
