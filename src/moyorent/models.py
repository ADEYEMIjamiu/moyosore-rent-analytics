"""Rent models: a naive district baseline, a linear model and gradient boosting,
plus a hedonic price index for city-level trends."""
from __future__ import annotations

import numpy as np
import pandas as pd
import lightgbm as lgb
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config as C
from .features import BOOLEAN, CATEGORICAL, FEATURES, NUMERIC, TARGET, TEXT_FLAGS


# ---------------------------------------------------------------- baseline
class DistrictMedianBaseline:
    """Predict rent = median €/m² of the listing's district × living space.
    This is how a human would 'eyeball' a fair rent, so any ML model must
    beat it to be worth deploying."""

    def fit(self, df):
        self.loc_ = df.groupby("loc", observed=True)["rent_sqm"].median()
        self.city_ = df.groupby("city", observed=True)["rent_sqm"].median()
        return self

    def predict(self, df):
        sqm = df["loc"].astype(str).map(self.loc_.rename(index=str))
        sqm = sqm.fillna(df["city"].astype(str).map(self.city_.rename(index=str)))
        return np.log(sqm.to_numpy(dtype=float) * df["livingSpace"].to_numpy())


# ---------------------------------------------------------------- ridge
def make_ridge(alpha: float = 1.0):
    num = NUMERIC + BOOLEAN + list(TEXT_FLAGS) + ["desc_len"]
    pre = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", min_frequency=10), CATEGORICAL),
    ])
    return make_pipeline(pre, Ridge(alpha=alpha))


def ridge_frame(df):
    """Ridge's OneHotEncoder wants strings rather than pandas categoricals."""
    X = df[FEATURES].copy()
    for c in CATEGORICAL:
        X[c] = X[c].astype(str)
    X["livingSpace"] = np.log(X["livingSpace"])  # rent is ~proportional to space -> log-log
    return X


# ---------------------------------------------------------------- LightGBM
LGBM_PARAMS = dict(
    n_estimators=2000, learning_rate=0.03, num_leaves=63, min_child_samples=20,
    subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
    random_state=C.RANDOM_STATE, verbose=-1, n_jobs=2,
)


def tune_lgbm(train: pd.DataFrame, grid=None, n_splits=3):
    """Small, principled search over the two parameters that matter most for
    tabular GBMs (tree complexity and leaf size), with early stopping choosing
    the number of trees. Returns (best_params, cv_table)."""
    grid = grid or [
        {"num_leaves": nl, "min_child_samples": mcs}
        for nl in (31, 63, 127) for mcs in (10, 30)
    ]
    rows = []
    kf = KFold(n_splits, shuffle=True, random_state=C.RANDOM_STATE)
    for g in grid:
        maes, iters = [], []
        for tr, va in kf.split(train):
            m = LGBMRegressor(**{**LGBM_PARAMS, **g})
            m.fit(train.iloc[tr][FEATURES], train.iloc[tr][TARGET],
                  eval_set=[(train.iloc[va][FEATURES], train.iloc[va][TARGET])],
                  callbacks=[lgb.early_stopping(100, verbose=False)])
            p = m.predict(train.iloc[va][FEATURES], num_iteration=m.best_iteration_)
            maes.append(mean_absolute_error(np.exp(train.iloc[va][TARGET]), np.exp(p)))
            iters.append(m.best_iteration_)
        rows.append({**g, "cv_mae_eur": np.mean(maes), "best_iter": int(np.mean(iters))})
    table = pd.DataFrame(rows).sort_values("cv_mae_eur")
    best = table.iloc[0]
    params = {**LGBM_PARAMS, "num_leaves": int(best.num_leaves),
              "min_child_samples": int(best.min_child_samples),
              "n_estimators": int(best.best_iter)}
    return params, table


# ---------------------------------------------------------------- metrics
def evaluate(y_log_true, y_log_pred) -> dict:
    yt, yp = np.exp(y_log_true), np.exp(y_log_pred)
    return {
        "MAE_eur": mean_absolute_error(yt, yp),
        "MedAE_eur": float(np.median(np.abs(yt - yp))),
        "MAPE_pct": float(np.mean(np.abs(yt - yp) / yt) * 100),
        "R2_log": r2_score(y_log_true, y_log_pred),
        "within_10pct": float(np.mean(np.abs(yp / yt - 1) <= 0.10) * 100),
    }


# ---------------------------------------------------------------- hedonic index
def hedonic_index(df: pd.DataFrame, n_boot: int = 200) -> pd.DataFrame:
    """Quality-adjusted rent index per city.

    Raw median €/m² moves when the *mix* of listed flats changes (e.g. more new
    builds in one scrape). A hedonic regression holds flat characteristics
    fixed: log(rent) ~ snapshot dummies + district + log(space) + rooms + quality.
    exp(snapshot coefficient) - 1 = % change vs. Sep 2018 for an identical flat.
    Bootstrap resampling gives a 90 % confidence band.
    """
    rng = np.random.default_rng(C.RANDOM_STATE)
    out = []
    for city, g in df.groupby("city", observed=True):
        X = pd.get_dummies(pd.DataFrame({
            "snap": pd.Categorical(g["snapshot"], categories=list(C.SNAPSHOTS)),
            "loc": g["loc"].astype(str),
            "cond": g["condition"].astype(str),
            "qual": g["interiorQual"].astype(str),
        }), drop_first=True).astype(float)
        X["log_space"] = np.log(g["livingSpace"].to_numpy())
        X["rooms"] = g["noRooms"].fillna(g["noRooms"].median()).to_numpy()
        X["new"] = g["newlyConst"].fillna(0).to_numpy()
        y = g[TARGET].to_numpy()
        snap_cols = [c for c in X.columns if c.startswith("snap_")]

        def fit(idx):
            lr = LinearRegression().fit(X.iloc[idx], y[idx])
            return dict(zip(X.columns, lr.coef_))

        point = fit(np.arange(len(g)))
        boots = [fit(rng.integers(0, len(g), len(g))) for _ in range(n_boot)]
        out.append({"city": city, "snapshot": "Sep18", "index_pct": 0.0, "lo": 0.0, "hi": 0.0, "n": len(g)})
        for col in snap_cols:
            b = np.array([bb[col] for bb in boots])
            out.append({
                "city": city, "snapshot": col.replace("snap_", ""),
                "index_pct": (np.exp(point[col]) - 1) * 100,
                "lo": (np.exp(np.percentile(b, 5)) - 1) * 100,
                "hi": (np.exp(np.percentile(b, 95)) - 1) * 100,
                "n": len(g),
            })
    return pd.DataFrame(out)


def annual_trend(index: pd.DataFrame) -> pd.DataFrame:
    """Fit a straight line through each city's hedonic index (months since
    Sep 2018) and express it as % per year, with a one-year extrapolation.
    Four time points is a short series, so this is an indicative trend, not a
    forecast with strong guarantees (discussed in the report)."""
    months = {"Sep18": 0, "May19": 8, "Oct19": 13, "Feb20": 17}
    rows = []
    for city, g in index.groupby("city"):
        x = g["snapshot"].map(months).to_numpy(dtype=float)
        y = np.log1p(g["index_pct"].to_numpy() / 100)
        slope, intercept = np.polyfit(x, y, 1)
        resid = y - (slope * x + intercept)
        se = np.sqrt(resid @ resid / (len(x) - 2) / ((x - x.mean()) @ (x - x.mean())))
        rows.append({
            "city": city,
            "trend_pct_per_year": (np.exp(slope * 12) - 1) * 100,
            "trend_se_pct": se * 12 * 100,
            "projected_feb21_pct_vs_sep18": (np.exp(slope * 29 + intercept) - 1) * 100,
        })
    return pd.DataFrame(rows).sort_values("trend_pct_per_year", ascending=False)
