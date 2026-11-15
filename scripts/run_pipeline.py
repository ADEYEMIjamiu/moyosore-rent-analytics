"""End-to-end pipeline: clean -> explore -> model -> explain -> trend -> detect.

Run from the repository root:
    python scripts/run_pipeline.py

Every table and figure used in the report is written to reports/.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import joblib  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import shap  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402
from sklearn.metrics import precision_recall_curve  # noqa: E402
from sklearn.model_selection import KFold  # noqa: E402

from moyorent import anomaly, config as C, data, features as F, models as M, viz  # noqa: E402

T0 = time.time()
C.TABLE_DIR.mkdir(parents=True, exist_ok=True)
viz.setup()
metrics: dict = {}


def log(msg):
    print(f"[{time.time() - T0:6.1f}s] {msg}", flush=True)


def table(df: pd.DataFrame, name: str):
    df.to_csv(C.TABLE_DIR / f"{name}.csv", index=False, float_format="%.4f")


# ============================================================ 1. data
log("1  loading and cleaning")
df, clean_log = data.build_processed()
clean_log["removed"] = (-clean_log["rows"].diff()).fillna(0).astype(int)
table(clean_log, "01_cleaning_log")
metrics["n_clean"] = len(df)

train_raw = df[df["snapshot"] != C.TEST_SNAPSHOT]
vocab = F.fit_location_vocab(train_raw)
full = F.make_features(df, vocab)
train = full[full["snapshot"] != C.TEST_SNAPSHOT].reset_index(drop=True)
test = F.align_categories(train, full[full["snapshot"] == C.TEST_SNAPSHOT]).reset_index(drop=True)
metrics.update(n_train=len(train), n_test=len(test), n_locations=len(vocab))
log(f"   clean={len(df):,} train={len(train):,} test={len(test):,} districts={len(vocab)}")

# ============================================================ 2. EDA
log("2  exploratory analysis")
city_summary = (full.groupby("city", observed=True)
                .agg(listings=("baseRent", "size"), median_rent=("baseRent", "median"),
                     median_space=("livingSpace", "median"), median_sqm=("rent_sqm", "median"),
                     p10_sqm=("rent_sqm", lambda s: s.quantile(.1)),
                     p90_sqm=("rent_sqm", lambda s: s.quantile(.9)))
                .reset_index().sort_values("median_sqm", ascending=False))
table(city_summary, "02_city_summary")

# Fig 1: distribution of €/m² per city
order = city_summary["city"].tolist()
fig, ax = plt.subplots(figsize=(8, 4))
bp = ax.boxplot([full.loc[full.city == c, "rent_sqm"] for c in order], vert=False,
                showfliers=False, widths=0.55, patch_artist=True,
                medianprops=dict(color=viz.INK, linewidth=2))
for patch, c in zip(bp["boxes"], order):
    patch.set(facecolor=viz.CITY_COLOR[c], alpha=0.85, edgecolor="#fcfcfb")
ax.set_yticks(range(1, len(order) + 1), [viz.label(c) for c in order])
ax.invert_yaxis()
ax.set_xlabel("Cold rent, € per m² (box = middle 50 % of listings, line = median)")
ax.set_title("Munich is the most expensive Big-7 market; Berlin sits mid-table")
viz.save(fig, "fig01_rent_sqm_by_city")

# Fig 2: Berlin districts
ber = full[full.city == "Berlin"].groupby("district").agg(
    n=("rent_sqm", "size"), median_sqm=("rent_sqm", "median")).query("n >= 40").sort_values("median_sqm")
table(ber.reset_index(), "03_berlin_districts")
sel = pd.concat([ber.head(8), ber.tail(8)])
fig, ax = plt.subplots(figsize=(8, 5.2))
colors = [viz.SERIES[1] if v >= ber.median_sqm.median() else viz.ACCENT for v in sel.median_sqm]
ax.barh(sel.index, sel.median_sqm, color=colors, height=0.7, edgecolor="#fcfcfb", linewidth=2)
for i, v in enumerate(sel.median_sqm):
    ax.text(v + 0.2, i, f"€{v:.1f}", va="center", fontsize=9, color=viz.INK2)
ax.axvline(ber.median_sqm.median(), color=viz.MUTED, ls="--", lw=1)
ax.set_xlabel("Median cold rent, € per m² (districts with ≥ 40 listings)")
ax.set_title("Berlin: 8 cheapest vs. 8 most expensive districts")
viz.save(fig, "fig02_berlin_districts")
metrics["berlin_district_spread"] = [float(ber.median_sqm.min()), float(ber.median_sqm.max())]

# ============================================================ 3. models
log("3  modelling (temporal hold-out: train Sep18-Oct19, test Feb20)")
results, preds = [], {}

base = M.DistrictMedianBaseline().fit(train)
preds["District median baseline"] = base.predict(test)

ridge = M.make_ridge(alpha=1.0).fit(M.ridge_frame(train), train[F.TARGET])
preds["Ridge regression"] = ridge.predict(M.ridge_frame(test))

log("   tuning LightGBM (3-fold CV on training snapshots)")
params, cv_table = M.tune_lgbm(train)
table(cv_table, "04_lgbm_tuning")
lgbm = LGBMRegressor(**params).fit(train[F.FEATURES], train[F.TARGET])
preds["LightGBM (tuned)"] = lgbm.predict(test[F.FEATURES])
metrics["lgbm_params"] = {k: params[k] for k in ("num_leaves", "min_child_samples", "n_estimators", "learning_rate")}

# Without text flags: does listing semantics help?
no_txt = [f for f in F.FEATURES if not f.startswith("txt_") and f != "desc_len"]
lgbm_nt = LGBMRegressor(**params).fit(train[no_txt], train[F.TARGET])
preds["LightGBM without text features"] = lgbm_nt.predict(test[no_txt])

for name, p in preds.items():
    results.append({"model": name, **M.evaluate(test[F.TARGET], p)})

# Random split for comparison: how optimistic is a non-temporal evaluation?
rs = []
for tr, va in KFold(5, shuffle=True, random_state=C.RANDOM_STATE).split(full):
    a = full.iloc[tr]
    b = F.align_categories(a, full.iloc[va])
    m = LGBMRegressor(**params).fit(a[F.FEATURES], a[F.TARGET])
    rs.append(M.evaluate(b[F.TARGET], m.predict(b[F.FEATURES])))
results.append({"model": "LightGBM, random 5-fold CV (optimistic)", **pd.DataFrame(rs).mean().to_dict()})
res = pd.DataFrame(results)
table(res, "05_model_comparison")
print(res.round(3).to_string())

# Fig 3: model comparison
main = res.iloc[:3]
fig, ax = plt.subplots(figsize=(7, 2.8))
ax.barh(main.model, main.MAE_eur, color=[viz.MUTED, viz.MUTED, viz.ACCENT], height=0.6)
for i, v in enumerate(main.MAE_eur):
    ax.text(v + 3, i, f"€{v:.0f}  ({main.MAPE_pct.iloc[i]:.1f} % MAPE)", va="center", fontsize=9)
ax.invert_yaxis()
ax.set_xlim(0, main.MAE_eur.max() * 1.45)
ax.set_xlabel("Mean absolute error on Feb 2020 listings (€ per month, lower is better)")
ax.set_title("Gradient boosting cuts the error of a district-median rule of thumb")
viz.save(fig, "fig03_model_comparison")

# Per-city error
test_p = test.assign(pred=np.exp(preds["LightGBM (tuned)"]))
by_city = (test_p.groupby("city", observed=True)
           .apply(lambda g: pd.Series({"n": len(g),
                                       "MAE_eur": np.mean(np.abs(g.pred - g.baseRent)),
                                       "MAPE_pct": np.mean(np.abs(g.pred - g.baseRent) / g.baseRent) * 100,
                                       "bias_pct": np.median(g.pred / g.baseRent - 1) * 100}),
                  include_groups=False)
           .reset_index().sort_values("MAPE_pct"))
table(by_city, "06_error_by_city")

# Fig 4: predicted vs actual
fig, ax = plt.subplots(figsize=(5.2, 5))
ax.hexbin(test_p.baseRent, test_p.pred, gridsize=60, bins="log", cmap="Blues", xscale="log", yscale="log",
          mincnt=1, extent=(np.log10(150), np.log10(6000), np.log10(150), np.log10(6000)))
ax.plot([150, 6000], [150, 6000], color=viz.SERIES[1], lw=1.5)
ax.set_xlabel("Actual cold rent (€, log scale)")
ax.set_ylabel("Predicted fair rent (€, log scale)")
ax.set_title("Predicted vs. actual rent, Feb 2020 hold-out")
ax.grid(False)
viz.save(fig, "fig04_pred_vs_actual")

# ============================================================ 4. explainability
log("4  SHAP explanations")
sample = test.sample(2000, random_state=C.RANDOM_STATE)
explainer = shap.TreeExplainer(lgbm)
sv = explainer(sample[F.FEATURES])
imp = pd.DataFrame({"feature": F.FEATURES, "mean_abs_shap": np.abs(sv.values).mean(0)}) \
    .sort_values("mean_abs_shap", ascending=False)
imp["approx_rent_effect_pct"] = (np.exp(imp.mean_abs_shap) - 1) * 100
table(imp, "07_shap_importance")
plt.figure()
shap.plots.beeswarm(sv, max_display=12, show=False)
fig = plt.gcf()
fig.set_size_inches(8, 5.5)
plt.title("What drives fair rent? (SHAP values, log-rent scale)", loc="left", fontweight="bold")
viz.save(fig, "fig05_shap_summary")

# ============================================================ 5. trends
log("5  hedonic price index and trend")
idx = M.hedonic_index(full)
table(idx, "08_hedonic_index")
trend = M.annual_trend(idx)
table(trend, "09_trend")
raw_med = full.groupby(["city", "snapshot"], observed=True)["rent_sqm"].median().unstack()
table(raw_med.reset_index(), "10_raw_median_by_snapshot")

months = {"Sep18": 0, "May19": 8, "Oct19": 13, "Feb20": 17}
order_t = trend["city"].tolist()
fig, axes = plt.subplots(2, 4, figsize=(10, 4.8), sharex=True, sharey=True)
for ax, city in zip(axes.flat, order_t):
    g = idx[idx.city == city].assign(m=lambda d: d.snapshot.map(months)).sort_values("m")
    col = viz.CITY_COLOR[city]
    ax.fill_between(g.m, g.lo, g.hi, color=col, alpha=0.15, linewidth=0)
    ax.plot(g.m, g.index_pct, color=col, lw=2, marker="o", ms=5, markeredgecolor="#fcfcfb", markeredgewidth=1.5)
    ax.axhline(0, color=viz.MUTED, lw=0.8)
    tr = trend.set_index("city").loc[city, "trend_pct_per_year"]
    ax.set_title(f"{viz.label(city)}  ({tr:+.1f} %/yr)", fontsize=10)
    ax.text(17, g.index_pct.iloc[-1] + 1.2, f"{g.index_pct.iloc[-1]:+.1f}%", ha="center", fontsize=8, color=viz.INK2)
    ax.set_xticks(list(months.values()), ["Sep\n18", "May\n19", "Oct\n19", "Feb\n20"], fontsize=8)
axes.flat[-1].axis("off")
axes.flat[-1].text(0.02, 0.5, "Line: % change in rent for an\nidentical flat vs. Sep 2018\n(hedonic regression).\n\nShaded: 90 % bootstrap\ninterval.\n\nPanels sorted by annual\ntrend, fastest first.",
                   transform=axes.flat[-1].transAxes, va="center", fontsize=8.5, color=viz.INK2)
axes[0, 0].set_ylabel("% vs. Sep 2018")
axes[1, 0].set_ylabel("% vs. Sep 2018")
fig.suptitle("Quality-adjusted rents rose in every Big-7 city; Berlin grew slowest", x=0.01, ha="left",
             fontweight="bold", fontsize=12)
fig.tight_layout()
viz.save(fig, "fig06_hedonic_index")

# ============================================================ 6. anomaly detection
log("6  underpricing detection (out-of-fold fair rent for every listing)")
oof = anomaly.out_of_fold_predictions(full, params)
flags = anomaly.flag_listings(full, oof)
n_flag = int(flags.flag_underpriced.sum())
n_expl = int((flags.flag_underpriced & flags.explained).sum())
n_rev = int(flags.flag_for_review.sum())
metrics.update(flagged_underpriced=n_flag, flagged_explained=n_expl, flagged_for_review=n_rev,
               flag_rate_pct=n_flag / len(flags) * 100, review_rate_pct=n_rev / len(flags) * 100)
base_rate = {f: float(flags[f].mean() * 100) for f in anomaly.EXPLAINING_FLAGS}
flag_rate = {f: float(flags.loc[flags.flag_underpriced, f].mean() * 100) for f in anomaly.EXPLAINING_FLAGS}
table(pd.DataFrame({"flag": list(base_rate), "pct_all_listings": base_rate.values(),
                    "pct_flagged_listings": flag_rate.values()}), "11_text_flags_in_flagged")
review = flags[flags.flag_for_review].sort_values("residual_log")
table(review[["snapshot", "city", "district", "livingSpace", "noRooms", "baseRent", "fair_rent",
              "discount_pct"]].head(15), "12_top_review_queue")
review_by_city = flags.groupby("city", observed=True).flag_for_review.mean().mul(100).reset_index()
table(review_by_city, "13_review_rate_by_city")

log("   injection experiment on Feb20 hold-out")
inj_table, inj = anomaly.injection_experiment(test, preds["LightGBM (tuned)"], train)
table(inj_table, "14_injection_experiment")
print(inj_table.round(3).to_string())
# robustness: vary discount strength
sens = []
for lo, hi, lab in [(0.35, 0.50, "50-65 % cheaper"), (0.50, 0.65, "35-50 % cheaper"),
                    (0.65, 0.80, "20-35 % cheaper")]:
    tbl, _ = anomaly.injection_experiment(test, preds["LightGBM (tuned)"], train, discount=(lo, hi))
    sens.append(tbl.assign(scenario=lab))
table(pd.concat(sens), "15_injection_sensitivity")

# Fig 7: PR curves
fig, ax = plt.subplots(figsize=(6, 4.2))
y = inj.is_injected.to_numpy()
p5 = train.groupby("city", observed=True)["rent_sqm"].quantile(0.05)
scores = {"Model residual (ours)": inj.score_resid.to_numpy(),
          "City 5th-percentile rule": inj["city"].astype(str).map(p5.rename(index=str)).to_numpy() / inj.rent_sqm.to_numpy()}
from sklearn.ensemble import IsolationForest  # noqa: E402
cols = ["rent_sqm", "livingSpace", "noRooms", "yearConstructed", "t"]
fill = train[cols].median()
iso = IsolationForest(n_estimators=300, contamination=0.03, random_state=C.RANDOM_STATE).fit(train[cols].fillna(fill))
scores["Isolation Forest"] = -iso.score_samples(inj[cols].fillna(fill))
for (name, s), col in zip(scores.items(), [viz.ACCENT, viz.SERIES[1], viz.SERIES[2]]):
    pr, rc, _ = precision_recall_curve(y, s)
    ap = inj_table.set_index("detector").loc[name, "PR_AUC"]
    ax.plot(rc, pr, color=col, lw=2, label=f"{name} (AP {ap:.2f})")
ax.axhline(y.mean(), color=viz.MUTED, ls="--", lw=1)
ax.text(0.80, y.mean() + 0.02, "random guessing", color=viz.INK2, fontsize=8)
ax.set_xlabel("Recall (share of injected underpriced listings caught)")
ax.set_ylabel("Precision (share of flags that are injected)")
ax.set_title("Detecting injected underpriced listings, Feb 2020")
ax.legend(loc="lower left", fontsize=8, bbox_to_anchor=(0.0, 0.12))
ax.set_ylim(0, 1.02)
viz.save(fig, "fig07_detector_pr_curves")

# Fig 8: explanation for one listing in the review queue (Feb20, explained by SHAP)
log("   example explanation")
cand = flags[flags.flag_for_review & (flags.snapshot == "Feb20") & (flags.city == "Berlin")]
cand = cand.sort_values("residual_log").iloc[len(cand) // 2:len(cand) // 2 + 1]  # a typical case, not the extreme
if len(cand):
    row = F.align_categories(train, cand)
    sv1 = explainer(row[F.FEATURES])
    plt.figure()
    shap.plots.waterfall(sv1[0], max_display=10, show=False)
    fig = plt.gcf()
    fig.set_size_inches(8, 5)
    r = cand.iloc[0]
    plt.title(f"Why the model expects ~€{r.fair_rent:.0f} (asked: €{r.baseRent:.0f}) - "
              f"{r.livingSpace:.0f} m², {r.district}", loc="left", fontsize=10, fontweight="bold")
    viz.save(fig, "fig08_example_explanation")
    metrics["example_listing"] = {"district": r.district, "space": float(r.livingSpace), "asked": float(r.baseRent),
                                  "fair": float(r.fair_rent), "discount_pct": float(r.discount_pct)}

# ============================================================ 7. save
(C.ROOT / "models").mkdir(exist_ok=True)
joblib.dump({"model": lgbm, "features": F.FEATURES, "loc_vocab": vocab, "params": params},
            C.ROOT / "models" / "lgbm_fair_rent.joblib")
metrics["runtime_s"] = round(time.time() - T0, 1)
(C.ROOT / "reports" / "metrics.json").write_text(json.dumps(metrics, indent=2, default=float, ensure_ascii=False))
log("done")
