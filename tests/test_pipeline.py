"""Unit tests for the parts most likely to break silently.

Run with:  pytest -q
They use small synthetic frames, so they don't need the raw dataset.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from moyorent import anomaly, config as C, data, features as F, models as M  # noqa: E402


def synthetic(n=400, seed=0):
    rng = np.random.default_rng(seed)
    cities = rng.choice(C.BIG7, n)
    space = rng.uniform(25, 140, n)
    sqm = rng.uniform(9, 22, n)
    return pd.DataFrame({
        "scoutId": np.arange(n), "date": rng.choice(list(C.SNAPSHOTS), n),
        "regio1": "x", "regio2": cities, "regio3": rng.choice(["Mitte_Mitte", "Nord_Nord"], n),
        "geo_plz": rng.integers(10000, 99999, n), "baseRent": space * sqm, "livingSpace": space,
        "noRooms": rng.integers(1, 5, n), "floor": rng.integers(0, 6, n), "numberOfFloors": 6,
        "yearConstructed": rng.integers(1900, 2020, n), "lastRefurbish": np.nan,
        "picturecount": rng.integers(0, 20, n), "pricetrend": 3.0, "thermalChar": 120.0,
        "noParkSpaces": np.nan, "balcony": True, "hasKitchen": False, "cellar": True,
        "lift": False, "garden": False, "newlyConst": False, "typeOfFlat": "apartment",
        "condition": "well_kept", "interiorQual": "normal", "heatingType": "central_heating",
        "petsAllowed": np.nan, "energyEfficiencyClass": np.nan,
        "description": rng.choice(["Schöne Wohnung", "Nur mit WBS", "Wohnungstausch gesucht"], n),
        "facilities": "",
    })


def test_tidy_district():
    assert data.tidy_district("Prenzlauer_Berg_Prenzlauer_Berg") == "Prenzlauer Berg"
    assert data.tidy_district("Staaken_Spandau") == "Staaken Spandau"
    assert data.tidy_district(np.nan) == "unknown"


def test_cleaning_bounds_and_log():
    df = synthetic()
    df.loc[0, "livingSpace"] = 2           # too small
    df.loc[1, "baseRent"] = 50_000         # too expensive
    clean, log = data.clean(df)
    assert clean["livingSpace"].between(C.MIN_SPACE, C.MAX_SPACE).all()
    assert clean["baseRent"].between(C.MIN_RENT, C.MAX_RENT).all()
    assert log["rows"].is_monotonic_decreasing
    assert {"city", "district", "t", "rent_sqm"} <= set(clean.columns)


def test_text_flags():
    df = pd.DataFrame({"description": ["Nur mit WBS!", "Tauschwohnung", "möbliert", None],
                       "facilities": [None, None, None, "Wohngemeinschaft"]})
    out = F.add_text_flags(df)
    assert out["txt_wbs"].tolist() == [1, 0, 0, 0]
    assert out["txt_swap"].tolist() == [0, 1, 0, 0]
    assert out["txt_furnished"].tolist() == [0, 0, 1, 0]
    assert out["txt_shared"].tolist() == [0, 0, 0, 1]


def test_no_price_leakage_in_features():
    leaky = {"baseRent", "totalRent", "serviceCharge", "baseRentRange", "rent_sqm", "heatingCosts", F.TARGET}
    assert not leaky & set(F.FEATURES)


def test_unseen_district_is_pooled():
    clean, _ = data.clean(synthetic())
    vocab = {"Berlin|Mitte"}
    feats = F.make_features(clean, vocab)
    assert set(feats["loc"].astype(str)) <= {"Berlin|Mitte"} | {f"{c}|_other" for c in C.BIG7}


def test_baseline_and_metrics():
    clean, _ = data.clean(synthetic())
    feats = F.make_features(clean, F.fit_location_vocab(clean))
    pred = M.DistrictMedianBaseline().fit(feats).predict(feats)
    m = M.evaluate(feats[F.TARGET], pred)
    assert m["MAE_eur"] > 0 and 0 <= m["within_10pct"] <= 100
    perfect = M.evaluate(feats[F.TARGET], feats[F.TARGET])
    assert perfect["MAE_eur"] == pytest.approx(0)


def test_flagging_logic():
    clean, _ = data.clean(synthetic())
    feats = F.make_features(clean, F.fit_location_vocab(clean))
    fair = feats[F.TARGET].to_numpy().copy()
    fair[:5] += 1.0  # model thinks these 5 should cost e^1 ≈ 2.7x more
    out = anomaly.flag_listings(feats, fair)
    assert out["flag_underpriced"].sum() == 5
    # flags explained by WBS / swap text are removed from the review queue
    assert out["flag_for_review"].sum() == (out["flag_underpriced"] & ~out["explained"]).sum()
