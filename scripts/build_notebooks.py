"""Generate the three walkthrough notebooks (kept as code so they stay in sync
with src/). Run:  python scripts/build_notebooks.py && jupyter nbconvert --execute ..."""
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
SETUP = """import sys, json
from pathlib import Path
ROOT = Path.cwd().parent if Path.cwd().name == "notebooks" else Path.cwd()
sys.path.insert(0, str(ROOT / "src"))
import numpy as np, pandas as pd
from IPython.display import Image, display
from moyorent import config as C, data, features as F, models as M, anomaly
pd.set_option("display.precision", 2)
T = lambda name: pd.read_csv(C.TABLE_DIR / f"{name}.csv")
FIG = lambda name: display(Image(filename=str(C.FIG_DIR / f"{name}.png"), width=720))"""

NOTEBOOKS = {
    "01_data_and_eda.ipynb": [
        ("md", "# 1 · Data and exploratory analysis\n"
               "**Business question (Moyosore):** what is a *fair* cold rent for a given flat in a German "
               "metropolitan area, and how are rents moving?\n\n"
               f"Dataset: ImmoScout24 rental offers, Kaggle (see `data/README.md`)."),
        ("code", SETUP),
        ("md", "## 1.1 Load and clean\nEvery filter is logged so its effect can be reported."),
        ("code", "raw = data.load_raw()\nprint(raw.shape)\nclean, log = data.clean(raw)\nlog.assign(removed=(-log.rows.diff()).fillna(0).astype(int))"),
        ("md", "## 1.2 Missing values in the modelling columns"),
        ("code", "miss = clean[F.NUMERIC[:-1] + F.BOOLEAN + ['condition','interiorQual','energyEfficiencyClass']].isna().mean().mul(100)\nmiss.sort_values(ascending=False).round(1).to_frame('% missing')"),
        ("md", "## 1.3 City-level overview"),
        ("code", "T('02_city_summary')"),
        ("code", "FIG('fig01_rent_sqm_by_city')"),
        ("md", "## 1.4 District granularity: Berlin\nThe spread *within* Berlin is larger than the gap between most cities, "
               "so the model needs district-level location."),
        ("code", "FIG('fig02_berlin_districts')"),
        ("md", "## 1.5 Listing semantics in the free text"),
        ("code", "flags = F.add_text_flags(clean.copy())\nflags[list(F.TEXT_FLAGS)].mean().mul(100).round(2).to_frame('% of listings')"),
    ],
    "02_modelling_and_explainability.ipynb": [
        ("md", "# 2 · Fair-rent model and explainability\n"
               "Temporal hold-out: train on Sep 2018 to Oct 2019, test on the newest scrape (Feb 2020). "
               "This mimics deployment, where the model always prices *future* listings."),
        ("code", SETUP),
        ("code", "df = data.load_processed()\ntrain_raw = df[df.snapshot != C.TEST_SNAPSHOT]\nvocab = F.fit_location_vocab(train_raw)\n"
                 "full = F.make_features(df, vocab)\ntrain = full[full.snapshot != C.TEST_SNAPSHOT].reset_index(drop=True)\n"
                 "test = F.align_categories(train, full[full.snapshot == C.TEST_SNAPSHOT]).reset_index(drop=True)\nlen(train), len(test)"),
        ("md", "## 2.1 Hyper-parameter search (3-fold CV on training data)"),
        ("code", "T('04_lgbm_tuning')"),
        ("md", "## 2.2 Retrain the selected model and evaluate on Feb 2020"),
        ("code", "params = {**M.LGBM_PARAMS, **json.load(open(C.ROOT/'reports'/'metrics.json'))['lgbm_params']}\n"
                 "from lightgbm import LGBMRegressor\nlgbm = LGBMRegressor(**params).fit(train[F.FEATURES], train[F.TARGET])\n"
                 "M.evaluate(test[F.TARGET], lgbm.predict(test[F.FEATURES]))"),
        ("code", "T('05_model_comparison')"),
        ("code", "FIG('fig03_model_comparison')\nFIG('fig04_pred_vs_actual')"),
        ("code", "T('06_error_by_city')"),
        ("md", "## 2.3 Explainability (SHAP)"),
        ("code", "T('07_shap_importance').head(12)"),
        ("code", "FIG('fig05_shap_summary')"),
    ],
    "03_trends_and_anomaly_detection.ipynb": [
        ("md", "# 3 · Market trends and underpricing detection"),
        ("code", SETUP),
        ("md", "## 3.1 Hedonic (quality-adjusted) rent index"),
        ("code", "T('08_hedonic_index').pivot(index='city', columns='snapshot', values='index_pct')[list(C.SNAPSHOTS)]"),
        ("code", "T('09_trend')"),
        ("code", "FIG('fig06_hedonic_index')"),
        ("md", "Raw medians for comparison. These mix price change with changes in *which* flats were listed:"),
        ("code", "T('10_raw_median_by_snapshot')"),
        ("md", "## 3.2 Flagging underpriced listings\nOut-of-fold fair rent for every listing; flag if asking rent is "
               f"more than ~33 % below fair rent (log residual < -0.40)."),
        ("code", "m = json.load(open(C.ROOT/'reports'/'metrics.json'))\n{k: m[k] for k in ['flagged_underpriced','flagged_explained','flagged_for_review','review_rate_pct']}"),
        ("code", "T('11_text_flags_in_flagged')"),
        ("code", "T('12_top_review_queue')"),
        ("md", "## 3.3 Controlled injection experiment"),
        ("code", "T('14_injection_experiment')"),
        ("code", "T('15_injection_sensitivity')"),
        ("code", "FIG('fig07_detector_pr_curves')"),
        ("md", "## 3.4 Explaining a flag to a moderator"),
        ("code", "FIG('fig08_example_explanation')"),
    ],
}

for name, cells in NOTEBOOKS.items():
    nb = nbf.v4.new_notebook()
    nb.cells = [nbf.v4.new_markdown_cell(c) if t == "md" else nbf.v4.new_code_cell(c) for t, c in cells]
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(nb, ROOT / "notebooks" / name)
    print("wrote", name)
