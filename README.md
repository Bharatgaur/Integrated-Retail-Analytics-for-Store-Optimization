# Integrated Retail Analytics for Store Optimization and Demand Forecasting

> End-to-end analytics pipeline on weekly retail sales: preprocessing, anomaly detection, seasonality, store segmentation, department co-movement analysis, external-factor analysis and demand forecasting.

**Project status.** This started as an AlmaBetter capstone completed with AI assistance. In December 2026 I re-ran the whole pipeline, compared it with the original write-up and corrected the README. Every number below comes from a fresh `python main.py` run on 16 December 2026 (Python 3.11, latest package versions listed under [How to Run](#how-to-run)), not from the original write-up.

---

## Table of Contents
1. [Project Overview](#project-overview)
2. [Dataset](#dataset)
3. [Project Structure](#project-structure)
4. [Methodology and Measured Results](#methodology-and-measured-results)
5. [How to Run](#how-to-run)
6. [Business Hypotheses](#business-hypotheses)
7. [Known Limitations](#known-limitations)
8. [License and Data Source](#license-and-data-source)

---

## Project Overview

The project analyses weekly sales of a 45-store chain with three store types (A, B, C) and 81 departments.

| # | Component | Technique |
|---|-----------|-----------|
| 1 | Anomaly detection | Z-Score, IQR, Isolation Forest, consensus vote |
| 2 | Time-based analysis | Additive seasonal decomposition (52 weeks), monthly seasonal index, holiday effect |
| 3 | Store segmentation | K-Means and hierarchical clustering on 45 store profiles |
| 4 | Department co-movement | Pairwise correlation and an Apriori proxy (not true market basket analysis, see limitations) |
| 5 | External factors | Correlation and a standardized linear regression (CPI, unemployment, fuel price, temperature, markdowns) |
| 6 | Demand forecasting | SARIMA (one series), Random Forest, XGBoost, naive baselines |
| 7 | Strategy | Rule-based segment recommendations (hypotheses, not validated) |

---

## Dataset

Walmart Recruiting: Store Sales Forecasting (Kaggle competition data).

| File | Rows | Columns | Description |
|------|------|---------|-------------|
| `sales_data.csv` | 421,570 | 5 | Weekly sales per store and department (Store, Dept, Date, Weekly_Sales, IsHoliday) |
| `stores_data.csv` | 45 | 3 | Store type (A/B/C) and size |
| `features_data.csv` | 8,190 | 12 | Temperature, fuel price, five MarkDown columns, CPI, unemployment, holiday flag |

Date range: 2010-02-05 to 2012-10-26 (143 weeks). Dates in the file are `dd/mm/yyyy` and are parsed with `dayfirst=True`.

---

## Project Structure

```
.
├── data/                         # sales_data.csv, stores_data.csv, features_data.csv
├── notebooks/
│   └── Retail_Analytics_Capstone.ipynb   # original capstone notebook (not re-executed in the audit)
├── src/
│   ├── utils.py
│   ├── preprocessing.py          # load, merge, impute, clip negatives, feature engineering
│   ├── anomaly_detection.py      # Z-Score, IQR, Isolation Forest, consensus, capping
│   ├── time_series_analysis.py   # decomposition, seasonality, holiday effect
│   ├── segmentation.py           # K-Means + hierarchical clustering
│   ├── segmentation_evaluation.py
│   ├── market_basket.py          # department correlation + Apriori proxy
│   ├── external_factors.py
│   ├── forecasting.py            # SARIMA, Random Forest, XGBoost
│   └── strategy.py               # rule-based recommendations
├── visuals/                      # figures from the original notebook (not regenerated)
├── models/                       # .joblib files written by main.py
├── reports/                      # run_summary.txt written by main.py
├── main.py                       # runs all nine stages in order
└── requirements.txt
```

The figures in `visuals/` were produced by the original notebook and may not match the values below.

---

## Methodology and Measured Results

### 1. Data preprocessing

- Merged table: 421,570 rows, 16 columns; 33 columns after feature engineering.
- MarkDown missing values before imputation: MarkDown1 270,889 (64%), MarkDown2 310,322 (74%), MarkDown3 284,479 (67%), MarkDown4 286,603 (68%), MarkDown5 270,138 (64%). Filled with 0 (no promotion means no discount). No nulls remain afterwards.
- Negative `Weekly_Sales`: 1,285 rows (0.30%), clipped to 0 (returns and corrections).
- Features: year, month, week, quarter, weekend flag, total MarkDown and a has-MarkDown flag, log of store size, size bucket, encoded store type, rate-of-change of CPI, unemployment and fuel price, and `Sales_Lag1`, `Sales_Lag4`, `Sales_Roll4` (built per store and department after sorting by date; the rolling mean uses `shift(1)`).

### 2. Anomaly detection

| Method | Anomalies | % of rows |
|--------|-----------|-----------|
| Z-Score | 5,951 | 1.41% |
| IQR (per store and department) | 17,950 | 4.26% |
| Isolation Forest (contamination 2%) | 8,431 | 2.00% |
| **Consensus (at least 2 votes)** | **6,264** | **1.49%** |

Consensus anomalies are capped at the store-department 99th percentile before modelling. The most common reasons attached to the flagged rows: 2,699 unexplained statistical anomalies, 500 holiday weeks, 165 extreme-high sales and 51 holiday weeks with extreme-high sales; the rest are individual markdown events and other reasons.

### 3. Time-based analysis

- Additive decomposition of the chain-level weekly series (143 weeks, period 52). 5 of 143 weeks are flagged by the residual test (|Z| > 2.5); none of them is a holiday week (holiday weeks are 7.0% of all weeks).
- Monthly seasonal index (100 = yearly average):

| Jan | Feb | Mar | Apr | May | Jun | Jul | Aug | Sep | Oct | Nov | Dec |
|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|-----|
| 88.4 | 100.1 | 96.4 | 97.9 | 98.7 | 102.1 | 99.2 | 100.4 | 94.4 | 95.4 | 108.1 | 119.0 |

- Holiday lift (average holiday-week sales versus other weeks): 6.3% overall. Type A 5.85%, Type B 8.31%, Type C 0.09%.

### 4. Store segmentation

K-Means with k = 4 on 45 store profiles (10 features). Segment labels are the ones printed by the pipeline.

| Segment | Stores | Avg sales per department-week | Avg store size (sq ft) | Avg unemployment | Holiday lift (ratio) |
|---------|--------|------------------|------------------------|------------------|----------------------|
| S - Super | 18 | $22,370 | 188,272 | 7.30 | 1.06 |
| A - High | 11 | $13,423 | 127,440 | 9.34 | 1.09 |
| B - Mid | 8 | $8,964 | 40,356 | 8.74 | 1.00 |
| C - Low | 8 | $8,868 | 93,670 | 6.96 | 1.08 |

Quality (measured):

| Metric | Value |
|--------|-------|
| Silhouette, K-Means | 0.248 |
| Silhouette, hierarchical | 0.220 |
| Davies-Bouldin index | 1.259 |
| Calinski-Harabasz score | 20.3 |
| Adjusted Rand Index, K-Means vs hierarchical | 0.617 |
| Agreement with known store type (average dominant-type purity) | 81% |

The silhouette of about 0.25 indicates weak separation, and the high agreement with store type suggests the clusters largely recover store size and type. With only 45 stores, treat the segments as exploratory.

### 5. Department co-movement (not true basket analysis)

The data contains no transactions, so no real basket analysis is possible. `market_basket.py` builds a 6,435 store-week by 81 department matrix and does two things:

- Pairwise correlation of department sales. Strongest pairs: Dept 24 and 33 (0.975), 90 and 92 (0.972), 90 and 91 (0.970), 91 and 92 (0.966), 81 and 92 (0.961).
- Apriori on a binary "above-median activity" version of the matrix (top 25 departments by activity, average activity rate 44.7%). Highest lift: Dept 2 and 13 (support 0.476, confidence 0.952, lift 1.90).

These correlations probably reflect store size (large stores sell more of everything). The analysis does not control for that, so the pairs are hypotheses, not verified cross-selling opportunities.

### 6. External factors

Correlation with `Weekly_Sales` (chain level):

| Factor | Correlation |
|--------|-------------|
| MarkDown total | +0.065 |
| Unemployment | -0.026 |
| CPI | -0.021 |
| Fuel price | +0.001 |
| Temperature | -0.001 |

A standardized linear regression on a 50,000-row sample has R-squared 0.055, with log of store size the largest coefficient (4,867), then temperature (724), MarkDown total (607), CPI (-549), unemployment (-365), store type (327) and fuel price (-324). External factors explain little of the variation in sales; no causal claim is made.

### 7. Demand forecasting

Temporal split: train 2010-02-05 to 2012-08-31 (397,841 rows), test 2012-09-07 to 2012-10-26 (the last 8 weeks, 23,729 rows).

| Model | RMSE | MAE | MAPE | Notes |
|-------|------|-----|------|-------|
| Naive: last week's sales (`Sales_Lag1`) | 3,582 | 1,550 | 58% | baseline |
| Naive: 4-week rolling mean (`Sales_Roll4`) | 3,608 | 1,604 | 217% | baseline |
| Random Forest | 2,918 | 1,367 | 443% | 300 trees, depth 12 |
| **XGBoost** | **2,735** | **1,288** | 362% | 500 trees, depth 7 |
| SARIMA, Store 1 Dept 1 only | 2,560 | 1,496 | 6.2% | one series, not comparable with the rows above |

Against the last-week baseline, XGBoost lowers RMSE by about 24% and MAE by about 17%; Random Forest lowers them by about 19% and 12%.

Feature importance is dominated by recent sales: `Sales_Lag1` plus `Sales_Roll4` hold 97% of the Random Forest importance and 86% of the XGBoost importance.

How to read these numbers:

- The forecast is effectively one week ahead. Lag features are computed on the full table, so for test weeks 2 to 8 they contain the actual sales of earlier test weeks. A true 8-week-ahead forecast would be less accurate.
- Negative sales were clipped and anomalies were capped before the split, using thresholds computed on all data, so the test targets are the cleaned values, not the raw ones.
- MAPE is unreliable here because many store-department weeks have very small sales; RMSE and MAE are the better guides.

---

## How to Run

Tested on Windows 10 with Python 3.11 and the newest versions that `requirements.txt` resolved on 16 December 2026: pandas 3.1.2, numpy 2.4.6, scikit-learn 1.9.1, xgboost 3.2.0, statsmodels 0.15.0, matplotlib 3.11.2, seaborn 0.13.2, mlxtend 0.25.0, scipy 1.17.1, joblib 1.6.0. The requirements are not pinned, so results may vary with other versions.

```bash
conda create -n retail python=3.11 -y
conda activate retail
pip install -r requirements.txt
python main.py
```

On Windows set UTF-8 output first, otherwise the pipeline stops on a print statement containing an arrow character:

```powershell
$env:PYTHONUTF8="1"
python main.py
```

`main.py` runs all nine stages, saves four models (`kmeans_segmentation`, `segmentation_scaler`, `random_forest_forecast`, `xgboost_forecast`) to `models/` and writes `reports/run_summary.txt`.

---

## Business Hypotheses

`src/strategy.py` turns the segments into recommendations using fixed rules. These are hypotheses for testing, not results of an experiment:

- Inventory: segments S and A show lower sales variance, so safety stock could be reduced (the rule suggests 15 to 20%); segments B and C show higher variance, so keep or raise buffers.
- Pricing: segments S and A are treated as premium (rule: 3 to 5% price premium where competition allows); segments B and C are price-sensitive and lean on markdowns (active in 36 to 37% of weeks).
- Marketing: segments A and B sit in higher-unemployment regions (value-oriented local marketing); segments C and S sit in lower-unemployment regions (loyalty and premium assortment).

---

## Known Limitations

- Forecast accuracy is optimistic: one-step-ahead lags with actual values, and cleaned test targets (see section 7).
- Department "market basket" results are correlation and Apriori on aggregate sales, not transactions.
- Segmentation uses 45 stores and has a low silhouette score.
- External factors explain very little of sales variance (R-squared 0.055).
- Strategy recommendations are rule-based and have not been validated.
- No automated tests, no Docker or CI, and unpinned dependencies.
- Figures in `visuals/` and the notebook were not regenerated in this audit.

---

## License and Data Source

Code is released under GPL-3.0 (see `LICENSE`). The data comes from the Kaggle competition "Walmart Recruiting - Store Sales Forecasting"; check the competition rules before reusing or redistributing it.
