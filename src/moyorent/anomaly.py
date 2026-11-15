"""Underpricing detection for listing verification (the Moyosore use case).

Rental scams in German cities typically advertise an attractive flat well
below market rent to attract many replies quickly. We therefore define
"suspicious" as: asking rent far below the model's estimate of fair rent for
that exact flat and location.

There are no ground-truth scam labels in public data, so the detector is
evaluated by *controlled injection*: we take genuine listings, cut their rent
by a realistic scam discount, and measure how many the detector catches versus
how many genuine listings it wrongly flags.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score, precision_score, recall_score, f1_score
from sklearn.model_selection import KFold

from . import config as C
from .features import FEATURES, TARGET, TEXT_FLAGS

# Text flags that give a *legitimate* reason for a low rent.
EXPLAINING_FLAGS = ["txt_wbs", "txt_swap", "txt_senior", "txt_shared"]


def out_of_fold_predictions(df: pd.DataFrame, params: dict, n_splits: int = 5) -> np.ndarray:
    """Every listing is scored by a model that never saw it in training,
    otherwise the model would partly memorise the very rents it must judge."""
    oof = np.zeros(len(df))
    for tr, va in KFold(n_splits, shuffle=True, random_state=C.RANDOM_STATE).split(df):
        m = LGBMRegressor(**params).fit(df.iloc[tr][FEATURES], df.iloc[tr][TARGET])
        oof[va] = m.predict(df.iloc[va][FEATURES])
    return oof


def flag_listings(df: pd.DataFrame, pred_log: np.ndarray, threshold=C.UNDERPRICE_LOG_THRESHOLD):
    out = df.copy()
    out["fair_rent"] = np.exp(pred_log)
    out["residual_log"] = out[TARGET] - pred_log
    out["discount_pct"] = (1 - out["baseRent"] / out["fair_rent"]) * 100
    out["flag_underpriced"] = out["residual_log"] < threshold
    out["explained"] = out[EXPLAINING_FLAGS].sum(axis=1) > 0
    out["flag_for_review"] = out["flag_underpriced"] & ~out["explained"]
    return out


def injection_experiment(test: pd.DataFrame, pred_log: np.ndarray, iso_train: pd.DataFrame,
                         rate: float = 0.03, discount=(0.35, 0.65), seed: int = C.RANDOM_STATE):
    """Inject synthetic underpriced listings into the hold-out set and compare
    three detectors:
      1. Model residual (ours)        - rent vs. fair rent for this flat
      2. City percentile rule         - €/m² below the city's 5th percentile
      3. Isolation Forest             - generic unsupervised outlier score
    Returns (metrics_table, scored_frame)."""
    rng = np.random.default_rng(seed)
    t = test.copy()
    n_inj = int(rate * len(t))
    idx = rng.choice(len(t), n_inj, replace=False)
    factor = np.ones(len(t))
    factor[idx] = rng.uniform(*discount, n_inj)
    t["is_injected"] = 0
    t.iloc[idx, t.columns.get_loc("is_injected")] = 1
    t["baseRent"] = t["baseRent"] * factor
    t["rent_sqm"] = t["baseRent"] / t["livingSpace"]
    t[TARGET] = np.log(t["baseRent"])

    # 1. residual score (higher = more suspicious)
    score_resid = -(t[TARGET].to_numpy() - pred_log)
    flag_resid = score_resid > -C.UNDERPRICE_LOG_THRESHOLD

    # 2. city 5th-percentile rule (thresholds learned on training data)
    p5 = iso_train.groupby("city", observed=True)["rent_sqm"].quantile(0.05)
    city_p5 = t["city"].astype(str).map(p5.rename(index=str)).to_numpy()
    score_rule = city_p5 / t["rent_sqm"].to_numpy()
    flag_rule = t["rent_sqm"].to_numpy() < city_p5

    # 3. Isolation Forest on numeric profile incl. €/m²
    cols = ["rent_sqm", "livingSpace", "noRooms", "yearConstructed", "t"]
    fill = iso_train[cols].median()
    iso = IsolationForest(n_estimators=300, contamination=rate, random_state=seed)
    iso.fit(iso_train[cols].fillna(fill))
    score_iso = -iso.score_samples(t[cols].fillna(fill))
    flag_iso = iso.predict(t[cols].fillna(fill)) == -1

    y = t["is_injected"].to_numpy()
    rows = []
    for name, s, f in [("Model residual (ours)", score_resid, flag_resid),
                       ("City 5th-percentile rule", score_rule, flag_rule),
                       ("Isolation Forest", score_iso, flag_iso)]:
        rows.append({
            "detector": name,
            "precision": precision_score(y, f), "recall": recall_score(y, f),
            "F1": f1_score(y, f), "PR_AUC": average_precision_score(y, s),
            "flagged": int(f.sum()),
        })
    t["score_resid"] = score_resid
    return pd.DataFrame(rows), t
