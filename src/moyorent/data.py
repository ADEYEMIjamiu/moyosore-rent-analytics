"""Loading, scoping and cleaning the ImmoScout24 rental listings."""
from __future__ import annotations

import pandas as pd

from . import config as C

# Columns we actually use. Price-derived columns (totalRent, baseRentRange,
# serviceCharge, heatingCosts) are deliberately NOT loaded as features: they
# are set together with the rent and would leak the answer into the model.
USECOLS = [
    "scoutId", "date", "regio1", "regio2", "regio3", "geo_plz",
    "baseRent", "livingSpace", "noRooms", "floor", "numberOfFloors",
    "yearConstructed", "lastRefurbish", "picturecount", "pricetrend",
    "thermalChar", "noParkSpaces",
    "balcony", "hasKitchen", "cellar", "lift", "garden", "newlyConst",
    "typeOfFlat", "condition", "interiorQual", "heatingType", "petsAllowed",
    "energyEfficiencyClass", "description", "facilities",
]


def load_raw(path=C.RAW_CSV) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Download immo_data.csv from {C.DATASET_URL} "
            "and place it in data/raw/ (see data/README.md)."
        )
    return pd.read_csv(path, usecols=USECOLS, low_memory=False)


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (clean_df, cleaning_log). Every filter is logged so the report
    can show exactly how many rows each rule removed."""
    log = []

    def step(name, frame):
        log.append({"step": name, "rows": len(frame)})
        return frame

    df = step("raw (all Germany)", df)
    df = step("Big 7 cities only", df[df["regio2"].isin(C.BIG7)].copy())
    df = step("rent & space present", df.dropna(subset=["baseRent", "livingSpace"]))
    df = step(
        f"living space {C.MIN_SPACE}-{C.MAX_SPACE} m²",
        df[df["livingSpace"].between(C.MIN_SPACE, C.MAX_SPACE)],
    )
    df = step(
        f"cold rent €{C.MIN_RENT}-{C.MAX_RENT}",
        df[df["baseRent"].between(C.MIN_RENT, C.MAX_RENT)],
    )
    sqm = df["baseRent"] / df["livingSpace"]
    df = step(f"€/m² {C.MIN_SQM}-{C.MAX_SQM}", df[sqm.between(C.MIN_SQM, C.MAX_SQM)].copy())

    # Exact re-posts of the same flat inside one snapshot (same address-level
    # postcode, size, rent, rooms) would let the model "memorise" test rows.
    key = ["date", "geo_plz", "livingSpace", "baseRent", "noRooms", "floor"]
    df = step("drop duplicate re-posts", df.drop_duplicates(subset=key))

    # Implausible values -> missing (models can handle NaN; dropping would waste rows).
    df.loc[~df["yearConstructed"].between(1800, 2021), "yearConstructed"] = pd.NA
    df.loc[~df["lastRefurbish"].between(1900, 2021), "lastRefurbish"] = pd.NA
    df.loc[~df["floor"].between(-1, 40), "floor"] = pd.NA
    df.loc[~df["numberOfFloors"].between(1, 50), "numberOfFloors"] = pd.NA
    df.loc[~df["noRooms"].between(1, 10), "noRooms"] = pd.NA
    df.loc[~df["thermalChar"].between(5, 500), "thermalChar"] = pd.NA

    df["city"] = df["regio2"]
    df["district"] = df["regio3"].map(tidy_district)
    df["snapshot"] = df["date"]
    df["t"] = df["date"].map(C.SNAPSHOTS)
    df["rent_sqm"] = df["baseRent"] / df["livingSpace"]
    df = df.reset_index(drop=True)
    return df, pd.DataFrame(log)


def tidy_district(raw: str) -> str:
    """ImmoScout stores districts as e.g. 'Prenzlauer_Berg_Prenzlauer_Berg'
    (name repeated). Keep one copy and restore spaces."""
    if not isinstance(raw, str):
        return "unknown"
    parts = raw.split("_")
    half = len(parts) // 2
    if len(parts) % 2 == 0 and parts[:half] == parts[half:]:
        parts = parts[:half]
    return " ".join(parts)


def build_processed() -> tuple[pd.DataFrame, pd.DataFrame]:
    df, log = clean(load_raw())
    C.PROCESSED_CSV.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(C.PROCESSED_CSV, index=False, compression="gzip")
    return df, log


def load_processed() -> pd.DataFrame:
    return pd.read_csv(C.PROCESSED_CSV, low_memory=False)
