# Fair-Rent Prediction and Underpricing Detection in German Metropolitan Rental Markets

**Individual Project · BSc Data Science, AI & Digital Business · GISMA University of Applied Sciences**
Author: Adeyemi Jamiu Adegbenro

Business context: **[moyosore.de](https://moyosore.de)**, a rental-listing verification platform. Renters in Germany's
tight city markets are targeted by fake adverts that lure them with rents far below market. This project builds the
analytical core such a platform needs:

1. **Fair-rent model:** predicts the expected cold rent of a flat from its size, location (district) and features.
2. **Market trend analysis:** a quality-adjusted (hedonic) rent index for Germany's "Big 7" cities, 2018-2020.
3. **Underpricing detector:** flags listings priced far below their fair rent, explains *why* with SHAP, and filters
   out legitimate cheap flats (social-housing WBS, flat swaps, senior housing).

## Key results (temporal hold-out: trained on Sep 2018 to Oct 2019, tested on Feb 2020)

| Model | MAE (€/month) | MAPE | R² (log) | Within ±10 % |
|---|---|---|---|---|
| District-median baseline | 258 | 21.6 % | 0.69 | 32 % |
| Ridge regression | 200 | 16.2 % | 0.85 | 43 % |
| **LightGBM (tuned)** | **162** | **13.1 %** | **0.90** | **52 %** |

| Underpricing detector (3 % injected listings, 35-65 % below market) | Precision | Recall | PR-AUC |
|---|---|---|---|
| **Model residual (ours)** | **0.60** | **0.90** | **0.84** |
| City 5th-percentile rule | 0.33 | 0.69 | 0.57 |
| Isolation Forest | 0.03 | 0.04 | 0.04 |

Quality-adjusted rents rose in every Big-7 city between Sep 2018 and Feb 2020 (Cologne +10.6 %, Berlin +5.0 %).
Berlin's index stayed flat after mid-2019, which matches the timing of the Berlin rent freeze (*Mietendeckel*) reference date of 18 June 2019.

## Repository structure

```
moyosore-rent-analytics/
├── data/
│   ├── README.md              # dataset URL, download steps, excluded columns
│   ├── raw/                   # put immo_data.csv here (not committed)
│   └── processed/             # cleaned Big-7 subset (generated)
├── src/moyorent/
│   ├── config.py              # every constant / threshold in one place
│   ├── data.py                # loading, scoping, cleaning (with a logged audit trail)
│   ├── features.py            # location encoding, German text flags, feature list
│   ├── models.py              # baseline, ridge, LightGBM tuning, metrics, hedonic index
│   ├── anomaly.py             # out-of-fold fair rent, flagging, injection experiment
│   └── viz.py                 # consistent, colour-blind-safe figure style
├── scripts/
│   ├── run_pipeline.py        # end-to-end: produces every table and figure
│   └── build_notebooks.py     # regenerates the walkthrough notebooks
├── notebooks/
│   ├── 01_data_and_eda.ipynb
│   ├── 02_modelling_and_explainability.ipynb
│   └── 03_trends_and_anomaly_detection.ipynb
├── reports/
│   ├── figures/               # fig01 … fig08 (used in the report)
│   ├── tables/                # 01 … 15 CSV result tables
│   └── metrics.json
├── tests/test_pipeline.py     # 7 unit tests (no dataset needed)
└── requirements.txt
```

## How to reproduce

```bash
git clone https://github.com/ADEYEMIjamiu/moyosore-rent-analytics.git
cd moyosore-rent-analytics
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. download immo_data.csv from Kaggle into data/raw/  (see data/README.md)
# 2. run everything (≈ 6-7 min on a laptop)
python scripts/run_pipeline.py
# 3. optional: tests and notebooks
pytest -q
jupyter notebook notebooks/
```

All randomness is seeded (`RANDOM_STATE = 42`), so re-running gives identical numbers.

## Method in brief

- **Data:** [Apartment rental offers in Germany](https://www.kaggle.com/datasets/corrieaar/apartment-rental-offers-in-germany)
  (ImmoScout24, 268,850 adverts). Scoped to the Big 7 cities → **30,168 listings, 285 district categories** after cleaning.
- **Leakage control:** price-derived columns (`totalRent`, `baseRentRange`, `serviceCharge`, `heatingCosts`) are excluded;
  duplicate re-posts removed; the test set is the *newest* scrape, so the model never sees the future.
- **Target:** log(cold rent), since rent errors are proportional and the distribution is right-skewed.
- **Models:** district-median baseline → ridge regression (one-hot) → LightGBM (native categoricals, 6-config CV grid,
  early stopping).
- **Explainability:** SHAP TreeExplainer: global importance plus a per-listing "reason card" for moderators.
- **Trends:** hedonic regression per city with snapshot dummies; 200-sample bootstrap for 90 % intervals.
- **Anomaly detection:** 5-fold out-of-fold fair rent for every listing; flag if rent is more than about 33 % below fair value;
  evaluated by injecting synthetic underpriced listings into the hold-out set and comparing against two baselines.

## Limitations

- Asking rents, not contracted rents; data ends Feb 2020 (pre-COVID, pre-rent-cap ruling).
- No real scam labels: the injection test measures sensitivity to *price* anomalies only.
- Four time points limit how far the trend can be projected.

See the report for the full discussion.
