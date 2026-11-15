"""Central configuration: paths, scope and modelling constants.

Keeping every "magic number" here means each design decision is visible in
one place and can be justified (or changed) without hunting through code.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW_CSV = ROOT / "data" / "raw" / "immo_data.csv"
PROCESSED_CSV = ROOT / "data" / "processed" / "big7_clean.csv.gz"
FIG_DIR = ROOT / "reports" / "figures"
TABLE_DIR = ROOT / "reports" / "tables"

DATASET_URL = "https://www.kaggle.com/datasets/corrieaar/apartment-rental-offers-in-germany"

# The "Big 7" (A-Städte) are the standard grouping of Germany's largest,
# most liquid property markets used by valuation firms and the Bundesbank.
BIG7 = ["Berlin", "Hamburg", "München", "Köln", "Frankfurt_am_Main", "Stuttgart", "Düsseldorf"]

# Scrape snapshots in chronological order -> integer time index.
SNAPSHOTS = {"Sep18": 0, "May19": 1, "Oct19": 2, "Feb20": 3}
SNAPSHOT_MONTHS = {"Sep18": "2018-09", "May19": "2019-05", "Oct19": "2019-10", "Feb20": "2020-02"}
TEST_SNAPSHOT = "Feb20"  # temporal hold-out: train on the past, test on the newest scrape

# Plausibility bounds used during cleaning (documented in the report).
MIN_SPACE, MAX_SPACE = 15, 300          # m²
MIN_RENT, MAX_RENT = 100, 10_000        # € cold rent per month
MIN_SQM, MAX_SQM = 3, 60                # € per m²
MIN_DISTRICT_N = 15                     # rarer districts are pooled into "<city>_other"

RANDOM_STATE = 42

# Anomaly detection: flag a listing when its asking rent is this far below the
# model's out-of-fold "fair rent" (log scale; -0.40 ≈ 33 % below fair value).
UNDERPRICE_LOG_THRESHOLD = -0.40
