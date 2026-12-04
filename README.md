# Rental Price Prediction and Identification of Underpriced Rental Listings in Berlin Using Machine Learning

**Individual Project, BSc Data Science, AI & Digital Business, GISMA University of Applied Sciences**
Author: Adeyemi Jamiu Adegbenro

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ADEYEMIjamiu/moyosore-rent-analytics/blob/main/notebooks/Berlin_Rent_Prediction.ipynb)

## Business context

[moyosore.de](https://moyosore.de) helps renters check rental listings before they commit. A rent far below the market level is a common warning sign, but an underpriced listing is not necessarily fraudulent. This project estimates the fair cold rent of a Berlin flat and uses the gap between actual and predicted rent to identify listings that deserve a closer look.

## Objectives

1. Clean, preprocess and explore Berlin rental listings.
2. Build a baseline and compare it with Ridge Regression and LightGBM.
3. Evaluate the models with MAE, RMSE, MAPE and R².
4. Identify the most influential features with basic feature importance.
5. Use actual versus predicted rent to identify potentially underpriced listings and discuss the limitations.

## Results (test set: February 2020 listings, trained on September 2018 to October 2019)

| Model | MAE (EUR) | RMSE (EUR) | MAPE | R² |
|---|---|---|---|---|
| Baseline (neighbourhood median) | 241 | 351 | 24.1 % | 0.78 |
| Ridge Regression | 181 | 291 | 16.8 % | 0.85 |
| **LightGBM** | **153** | **252** | **14.0 %** | **0.89** |

* LightGBM reduces the mean absolute error by 36.5 % compared with the baseline.
* Living space and neighbourhood are the most influential features, followed by construction year and number of rooms.
* 81 of 2,653 test listings (3.1 %) ask at least 33 % less than their predicted rent. 4 of them mention a legitimate reason in the description (for example social housing), which leaves 77 for manual review.

## How to run

**Google Colab (recommended):** click the badge above, then Runtime > Run all. The notebook finds the data automatically (uploaded file, Kaggle download, or Google Drive) and takes about two minutes.

**Locally:**

```bash
git clone https://github.com/ADEYEMIjamiu/moyosore-rent-analytics.git
cd moyosore-rent-analytics
pip install -r requirements.txt
# optional: place immo_data.csv from Kaggle next to the notebook (see data/README.md)
jupyter notebook notebooks/Berlin_Rent_Prediction.ipynb
```

All randomness is seeded (`RANDOM_STATE = 42`), so results are reproducible.

## Repository structure

```
moyosore-rent-analytics/
├── notebooks/
│   └── Berlin_Rent_Prediction.ipynb   # full analysis, with outputs
├── reports/figures/                    # charts exported from the notebook
├── data/README.md                      # dataset source and download steps
├── requirements.txt
└── README.md
```

## Notebook contents

1. Setup and data loading
2. Berlin selection, attribute table and column choice (price columns that would leak the rent are excluded)
3. Data cleaning with a logged audit trail
4. Exploratory data analysis
5. Feature engineering (location, size, building, amenities, description keywords)
6. Time based train and test split
7. Baseline, Ridge Regression and LightGBM (small cross validated grid)
8. Model comparison
9. Feature importance (LightGBM gain and permutation importance)
10. Underpriced listing identification and fairness check by neighbourhood
11. Limitations, summary and conclusion

## Limitations

* Asking rents, not signed contract rents.
* Data ends in February 2020; the model must be retrained on current data before real use.
* No fraud labels: the project identifies unusually cheap listings, not fraud.
* Keyword matching on descriptions is simple and can miss legitimate reasons.
