# Georgia School Discrimination & Harassment Analysis (2015–2021)

An end-to-end, modern Python data science investigation of civil-rights harassment and bullying allegations across **all Georgia public schools** — combining **8,880 school-year observations** (2,382 schools across 225 districts) from four biennial **Civil Rights Data Collection (CRDC)** waves (`2015`, `2017`, `2020`, `2021`), enriched with **NCES Common Core of Data (CCD)** directory, racial enrollment, and district finance records plus **U.S. Census SAIPE** child poverty estimates.

> **Project Evolution:** Originally built in 2019 as an early data science exercise using a manual Selenium browser scraper (~604 schools from 2015) and an unregularized OLS linear model (`test R² = -1.51 × 10²⁴`). Those original notebooks are preserved in [`legacy/`](legacy/) to document the full methodological upgrade to modern Python data science best practices.

---

## Executive Summary & Key Findings

1. **The Reporting Paradox (Zero ≠ Zero):**
   - **93.0%** of Georgia school-years report `0` race-based harassment allegations, and **55.1%** of districts report `0` across all four survey waves.
   - Just the **top 10% of reporting districts account for 78.3%** of all reported race-based allegations statewide.
   - Among Georgia's 15 largest districts (100,000+ cumulative student-years), **Cherokee County** reports **1.80** race allegations per 1,000 student-years (301 total; 52.4% of schools reporting), while **Gwinnett County** — Georgia's largest district (712k student-years) — reports just **0.01/1k** (7 total), **Cobb County** reports **0.01/1k** (5 total), **Atlanta Public Schools** reports **0.03/1k** (6 total), and **Houston County** reports **0.00/1k** (0 total).
   - Schools reporting ≥1 race allegation in 2015 were **5.8× more likely** to report again in 2017 (**33.5%** vs. **5.8%**), confirming persistent school/district reporting regimes.

2. **The Middle School Inflection Point:**
   - **Middle schools account for 56.8% of all race-based allegations in Georgia** (1,034 of 1,819) despite representing only **22%** of student enrollment (Kruskal-Wallis $H = 304.5, p = 1.1 \times 10^{-65}$).
   - In a **Negative Binomial GLM** with `log(enrollment)` exposure offset and **district-clustered standard errors** ($N = 8,580$, 177 districts, variance-to-mean ratio = 9.66), Middle Schools exhibit a **6.06× higher incidence rate** than Elementary Schools (95% CI `[4.14, 8.88]`, $p = 2.2 \times 10^{-20}$), while High Schools exhibit a **1.83×** rate ($p = 0.034$).

3. **Why Naive Bivariate Correlations Mislead:**
   - In unadjusted comparisons, Majority-White schools report higher race-based allegation rates (**0.37/1k**) than No-Majority Diverse (**0.25/1k**), Majority-Hispanic (**0.19/1k**), and Majority-Black schools (**0.15/1k**).
   - Once we control simultaneously for school level, enrollment, locale, staffing, district poverty, and per-pupil spending **and cluster standard errors by district**, neither Simpson's Racial Diversity Index (IRR = 1.03, $p = 0.63$), Student-to-Teacher Ratio (IRR = 0.95, $p = 0.19$), Counselors per 1,000 (IRR = 0.91, $p = 0.41$), nor Security/SRO presence (IRR = 0.88, $p = 0.52$) remains statistically significant — demonstrating how district reporting infrastructure confounds naive school-level correlations.

4. **Leak-Free Machine Learning on Unseen Districts:**
   - Replacing the leaky 2019 OLS (`test R² = -1.51 × 10²⁴`) with a strict pre-incident feature set and **5-fold `StratifiedGroupKFold` grouped by district (`leaid`)**, **L2 Logistic Regression achieves OOF ROC-AUC = 0.684** (PR-AUC = 0.146, >2× the 7.0% base rate), slightly outperforming **HistGradientBoosting (0.665)** and **LightGBM (0.655)** because regularized linear models resist overfitting to district-specific reporting quirks.
   - **SHAP TreeExplainer** identifies **School Level (Elementary ↓, Middle ↑)**, **District Revenue/Poverty context**, **Racial Composition**, and **School Size** as the primary predictors of reporting likelihood.

---

## Visual Story

### 1. Multi-Year Trends Across All 5 Civil-Rights Bases (2015–2021)
![Temporal Trends by Civil-Rights Basis](reports/figures/01_temporal_trends_by_basis.png)

### 2. The Reporting Paradox Across Georgia's 15 Largest School Districts
![Reporting Paradox Across Large Districts](reports/figures/02_reporting_paradox_districts.png)

### 3. School Level Inflection Point & Racial Diversity Quintiles
![School Level and Diversity Analysis](reports/figures/03_diversity_and_level_analysis.png)

### 4. Multivariate Negative Binomial GLM (District-Clustered SEs)
![Negative Binomial GLM Forest Plot](reports/figures/04_nb_glm_forest_plot.png)

### 5. Leak-Free District-Grouped ML Benchmarks & SHAP Explainability
![ML Benchmarks and SHAP Drivers](reports/figures/05_ml_benchmarks_and_shap.png)

> **Interactive Map:** Open [`reports/interactive/georgia_schools_allegations_map.html`](reports/interactive/georgia_schools_allegations_map.html) in a browser to explore all Georgia public schools geographically with school-level demographics, staffing, and allegation metrics.

---

## Methodology Upgrade: v1 (2019) vs. v2 (Modern)

| Dimension | v1 (2019 Prototype in `legacy/`) | v2 (Modern Python DS Pipeline) |
| :--- | :--- | :--- |
| **Data Collection** | Manual Selenium + ChromeDriver scraping | Reproducible `httpx` REST client for [Urban Institute Education Data Portal API](https://educationdata.urban.org/) |
| **Coverage** | 604 overlapping GA schools, 1 year (`2015`) | **8,880 school-years** (2,382 schools, 225 districts), **4 waves** (`2015–2021`) |
| **Enrichment** | CRDC bullying + teacher counts only | CRDC + **CCD Directory** + **CCD Racial Enrollment** + **Census SAIPE Poverty** + **CCD District Finance** |
| **Data Engineering** | Manual loop & CSV concat in notebook | Typed **`polars`** ETL, sentinel-code cleaning (`-1/-2/-3/-9`), **Parquet** storage, `pyproject.toml` |
| **Statistical Modeling** | Raw unnormalized counts & bivariate splits | Enrollment-normalized rates, 95% bootstrap CIs, **Negative Binomial GLM** (`offset = log(enrollment)`, district-clustered SEs) |
| **Machine Learning** | Leaky OLS (`R² = -1.51 × 10²⁴`) on random split | Leak-free `sklearn`/`LightGBM` pipelines, **`StratifiedGroupKFold` by district**, Tweedie regression, **SHAP** explainability |
| **Quality Assurance** | None | Automated **`pytest`** unit & data-contract tests (including leakage guards) + **`ruff`** linting |

---

## Project Structure

```text
├── pyproject.toml                             # Modern PEP 621 dependencies, Ruff & Pytest config
├── src/school_discrimination/
│   ├── config.py                              # Paths, API URLs, FIPS=13, NCES/CRDC code maps
│   ├── data_fetcher.py                        # Paginated, retry-safe httpx API client + Parquet cache
│   ├── features.py                            # Polars cleaning, Simpson/Shannon diversity, staffing & finance joins
│   ├── stats.py                               # Bootstrap CIs, Kruskal-Wallis, Negative Binomial GLM, reporting paradox
│   ├── modeling.py                            # Leak-free district-grouped CV (LogReg, HGB, LightGBM, Tweedie) + SHAP
│   └── viz.py                                 # Publication-grade Matplotlib/Seaborn + interactive Plotly map
├── scripts/
│   └── run_pipeline.py                        # End-to-end CLI to build panel, run models, and export figures/JSON
├── notebooks/
│   └── georgia_school_discrimination_analysis.ipynb  # Executed narrative report with inline outputs & charts
├── data/processed/
│   └── georgia_schools_panel_2015_2021.parquet       # Clean, typed multi-year Georgia school panel
├── reports/
│   ├── analysis_summary.json                  # Machine-readable summary of all statistical & ML outputs
│   ├── figures/                               # High-DPI static PNG figures
│   └── interactive/                           # Interactive Plotly HTML map
├── tests/
│   └── test_pipeline.py                       # Unit & data-quality tests (leakage guard, diversity math, schema)
└── legacy/                                    # Original 2019 Selenium & exploratory notebooks
```

---

## Quickstart

```bash
# 1. Create a virtual environment (Python 3.11+) and install the package
python3.11 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# 2. Run the full analysis & visualization pipeline (uses cached Parquet; add --fetch to re-query API)
python scripts/run_pipeline.py

# 3. Run unit & data-quality tests and linter
pytest -v
ruff check src/ scripts/ tests/

# 4. Launch the interactive narrative notebook
jupyter lab notebooks/georgia_school_discrimination_analysis.ipynb
```

---

## Data Sources & Acknowledgements
- **Civil Rights Data Collection (CRDC)** — U.S. Department of Education, Office for Civil Rights (`2015`, `2017`, `2020`, `2021`)
- **Common Core of Data (CCD)** — National Center for Education Statistics (Directory, Enrollment by Race, District Finance)
- **Small Area Income and Poverty Estimates (SAIPE)** — U.S. Census Bureau
- All datasets accessed programmatically via the [Urban Institute Education Data Portal API](https://educationdata.urban.org/documentation/).
- Original 2019 Medium write-up: [Analyzing Discrimination in Schools](https://medium.com/@kevinlwebb/analyzing-discrimination-in-schools-3097b5379607)
