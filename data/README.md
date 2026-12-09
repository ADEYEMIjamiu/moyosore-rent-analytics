# Data

## Source

**Apartment rental offers in Germany** (ImmoScout24 listings), published on Kaggle by Corrie Bartelheimer (check the licence on the Kaggle page before reuse):

https://www.kaggle.com/datasets/corrieaar/apartment-rental-offers-in-germany

- File used: `immo_data.csv` (268,850 rows × 49 columns, ~285 MB)
- Four scrape dates: Sep 2018, May 2019, Oct 2019, Feb 2020
- Each row is one rental advert, with cold rent (`baseRent`), size, rooms, location (state / city / district / postcode), building facts and the free-text description.

## How to get it

1. In Colab or locally, nothing needs to be done: the notebook downloads `immo_data.csv` from Kaggle automatically with `kagglehub` the first time it runs.
2. To get the file manually, download the dataset zip from the link above and unzip `immo_data.csv`.

The raw file is not committed to Git because of its size and licence (see `.gitignore`). The project uses only the Berlin listings (10,406 before cleaning, 10,055 after).

## Columns deliberately excluded from modelling

| Column | Why excluded |
|---|---|
| `totalRent`, `baseRentRange` | Derived from the target (cold rent), so it would leak the target |
| `serviceCharge`, `heatingCosts` | Set by the landlord together with the rent; using them would let the model "read" the price |
| `street`, `houseNumber` | Too sparse / identifying; location is captured at district level |
| `telekom*`, `electricity*` | Mostly missing, unrelated to the rent |
