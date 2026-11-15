"""Feature engineering.

Two ideas matter here:
1. *Location granularity*: rents vary far more between districts than between
   flats, so the city+district key is the single most important feature.
2. *Listing semantics*: some listings are cheap for legitimate reasons that
   are only visible in the free text (social-housing WBS flats, flat swaps,
   senior housing). Without these flags an anomaly detector would wrongly
   treat them as suspicious.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

TEXT_FLAGS = {
    "txt_wbs": r"\bWBS\b|Wohnberechtigungsschein",
    "txt_swap": r"Tausch",
    "txt_furnished": r"möbliert|furnished",
    "txt_temporary": r"befristet|Zwischenmiete|zeitlich begrenzt",
    "txt_senior": r"Senioren|betreutes Wohnen|Seniorenwohn",
    "txt_shared": r"\bWG\b|Wohngemeinschaft",
}

NUMERIC = [
    "livingSpace", "noRooms", "floor", "numberOfFloors", "yearConstructed",
    "lastRefurbish", "picturecount", "pricetrend", "thermalChar", "noParkSpaces", "t",
]
BOOLEAN = ["balcony", "hasKitchen", "cellar", "lift", "garden", "newlyConst"]
CATEGORICAL = [
    "city", "loc", "typeOfFlat", "condition", "interiorQual",
    "heatingType", "petsAllowed", "energyEfficiencyClass",
]
FEATURES = NUMERIC + BOOLEAN + list(TEXT_FLAGS) + ["desc_len"] + CATEGORICAL
TARGET = "log_rent"


def add_text_flags(df: pd.DataFrame) -> pd.DataFrame:
    text = df["description"].fillna("") + " " + df["facilities"].fillna("")
    for name, pattern in TEXT_FLAGS.items():
        df[name] = text.str.contains(pattern, case=False, regex=True).astype(int)
    df["desc_len"] = df["description"].fillna("").str.len()
    return df


def fit_location_vocab(train: pd.DataFrame) -> set[str]:
    """Districts with enough training listings to get their own category."""
    key = train["city"] + "|" + train["district"]
    counts = key.value_counts()
    return set(counts[counts >= C.MIN_DISTRICT_N].index)


def make_features(df: pd.DataFrame, loc_vocab: set[str]) -> pd.DataFrame:
    df = df.copy()
    key = df["city"] + "|" + df["district"]
    df["loc"] = key.where(key.isin(loc_vocab), df["city"] + "|_other")
    for b in BOOLEAN:
        df[b] = df[b].astype("float")
    df = add_text_flags(df)
    for c in CATEGORICAL:
        df[c] = df[c].fillna("missing").astype("category")
    df[TARGET] = np.log(df["baseRent"])
    return df


def align_categories(train: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """Give `other` exactly the category levels seen in training (unseen -> NaN)."""
    other = other.copy()
    for c in CATEGORICAL:
        other[c] = pd.Categorical(other[c].astype(str), categories=train[c].cat.categories)
    return other
