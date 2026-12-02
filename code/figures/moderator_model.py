"""Linear mixed-effects regression of coupling strength on static building attributes at W4h.

Reads results/theta and data/buildings.csv. Writes figures/moderator_coefficients_reml.png,
figures/moderator_coefficients_full_reml.csv, and figures/driver_baseline_signs.csv.
"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import common
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import statsmodels.formula.api as smf
import warnings

warnings.filterwarnings("ignore")

from common import BUILDINGS
from common import load_pcorr_series


RUNSET, PAPER = common.parse_args()
USE_ML = "--ml" in sys.argv
if USE_ML:
    sys.argv.remove("--ml")
REML = not USE_ML
FIT_TAG = "reml" if REML else "ml"
CLEAN = "--clean" in sys.argv or PAPER
OUT = Path(str(common.FIGURES) if CLEAN
           else str(common.FIGURES))
OUT.mkdir(parents=True, exist_ok=True)

STATIC_KEEP = ["year_built", "floor_area_sqft", "height_m",
               "tree_canopy_pct", "water_pct"]
STATIC_LABELS = ["year built", "floor area", "height", "tree canopy", "water coverage"]

DRIVERS = ["temperature_c", "humidity", "wind_speed", "total_solar_received",
           "traffic_ml", "traffic_fr", "traffic_or"]
DSHORT = common.DRIVER_SHORT
# Plain-English driver names for heatmap column labels (display only; DSHORT
# stays as-is for the baseline_signs CSV and console output).
DPLAIN = common.DRIVER_NAME_WRAP          # canonical, see common.py


# ── Static features ──────────────────────────────────────────────
m = pd.read_csv("data/buildings.csv")
static = (m[m["building"].isin(BUILDINGS)]
          [["building", "floor_area_sqft", "year_built", "height_m",
            "type"]]
          .set_index("building"))
# Both are columns of data/buildings.csv already.
static["tree_canopy_pct"] = m.set_index("building")["tree_canopy_pct"]
static["water_pct"] = m.set_index("building")["water_pct"]

static = static.dropna(subset=STATIC_KEEP + ["type"])
print(f"Buildings: {len(static)}/{len(BUILDINGS)}")


# ── Load w4h pcorr ───────────────────────────────────────────────
def find_w4h(alias):
    runs = common.find_runs(alias, "w4h", RUNSET)
    for r in runs:
        pcorr, drivers, bm = load_pcorr_series(r)
        if "total_solar_received" in drivers and bm is not None:
            return pcorr, drivers, bm
    return None, None, None


def week_to_month(period):
    try:
        yr = int(str(period)[:4])
        wk = int(str(period).split("W")[1])
        return pd.Timestamp.fromisocalendar(yr, wk, 1).month
    except Exception:
        return None


rows = []
for a in static.index:
    pcorr, drivers, bm = find_w4h(a)
    if pcorr is None:
        print(f"skip {a}: no w4h run"); continue
    bm = bm.copy().reset_index(drop=True)
    bm["month"] = bm["period"].apply(week_to_month)
    bm = bm.dropna(subset=["month"])
    for i, brow in bm.iterrows():
        row = {"building": a,
               "month": int(brow["month"]),
               "hour_bucket": int(brow["hour_bucket"]),
               "day_type": brow["day_type"],
               "type": static.loc[a, "type"]}
        for c in STATIC_KEEP:
            row[c] = static.loc[a, c]
        for d_idx, d in enumerate(drivers):
            row[f"pcorr_{d}"] = pcorr[i, d_idx]
        rows.append(row)

df = pd.DataFrame(rows)
print(f"n_rows={len(df)}, buildings={df['building'].nunique()}")
assert df["building"].nunique() == len(BUILDINGS)

baseline_signs = {d: df[f"pcorr_{d}"].mean() for d in DRIVERS}
baseline_pos_frac = {d: (df[f"pcorr_{d}"] > 0).mean() for d in DRIVERS}
print("\nBaseline signed pcorr per driver (fleet mean):")
for d in DRIVERS:
    print(f"  {DSHORT[d]:6}  mean={baseline_signs[d]:+.4f}  (positive in {100*baseline_pos_frac[d]:.0f}% of blocks)")
if not CLEAN and RUNSET == common.DEFAULT_RUNSET:
    pd.DataFrame({
        "driver": [DSHORT[d] for d in DRIVERS],
        "mean_signed_pcorr": [baseline_signs[d] for d in DRIVERS],
        "positive_block_fraction": [baseline_pos_frac[d] for d in DRIVERS],
    }).to_csv(OUT / "driver_baseline_signs.csv", index=False)
    print(f"saved {OUT / 'driver_baseline_signs.csv'}")


# ── Feature engineering ─────────────────────────────────────────
# Cyclic hour (6 buckets, period=6)
df["hour_sin"] = np.sin(df["hour_bucket"] * 2 * np.pi / 6)
df["hour_cos"] = np.cos(df["hour_bucket"] * 2 * np.pi / 6)
# Cyclic month (period=12)
df["month_sin"] = np.sin(df["month"] * 2 * np.pi / 12)
df["month_cos"] = np.cos(df["month"] * 2 * np.pi / 12)
# Standardize statics
for c in STATIC_KEEP:
    df[f"{c}_z"] = (df[c] - df[c].mean()) / df[c].std()

# Also create absolute-value pcorr columns
for d in DRIVERS:
    df[f"abspcorr_{d}"] = df[f"pcorr_{d}"].abs()


# ── Fit mixed-effects model per driver ──────────────────────────
Z_TERMS = [f"{c}_z" for c in STATIC_KEEP]
formula_rhs = (" + ".join(Z_TERMS) + " + C(type)"
               " + hour_sin + hour_cos + C(day_type)"
               " + month_sin + month_cos")

def fit_all(prefix):
    """Fit one mixedlm per driver, using `{prefix}_{driver}` as the outcome."""
    r = {}
    for d in DRIVERS:
        y = f"{prefix}_{d}"
        df[y] = df[y].fillna(0)
        r[d] = smf.mixedlm(f"{y} ~ {formula_rhs}", df, groups=df["building"]).fit(reml=REML)
    return r

results = fit_all("abspcorr")         # |pcorr| variant → main paper primary


# ── Extract coefficients ────────────────────────────────────────
def extract(fit, term):
    tbl = fit.summary().tables[1].reset_index()
    tbl.columns = ["term", "coef", "se", "z", "p", "ci_low", "ci_high"]
    tbl["p"] = pd.to_numeric(tbl["p"], errors="coerce")
    tbl["coef"] = pd.to_numeric(tbl["coef"], errors="coerce")
    row = tbl[tbl["term"] == term]
    if len(row):
        return row["coef"].iloc[0], row["p"].iloc[0]
    return 0.0, 1.0


# Types actually present in the fleet (drop apartment ref, drop absent)
types_present = sorted(df["type"].dropna().unique())
type_terms = [f"C(type)[T.{t}]" for t in types_present if t != "Apartment"]
type_labels = [t for t in types_present if t != "Apartment"]

predictors = Z_TERMS + type_terms + [
    "hour_sin", "hour_cos", "C(day_type)[T.weekend]", "month_sin", "month_cos",
]
labels = STATIC_LABELS + type_labels + [
    "hour (sin)", "hour (cos)", "weekend", "month (sin)", "month (cos)",
]

n_p, n_d = len(predictors), len(DRIVERS)


def build_grid(res_dict):
    coef = np.zeros((n_p, n_d)); pval = np.ones((n_p, n_d))
    for j, d in enumerate(DRIVERS):
        for i, t in enumerate(predictors):
            coef[i, j], pval[i, j] = extract(res_dict[d], t)
    return coef, pval

coef, pval = build_grid(results)             # |pcorr|

if PAPER:
    full = []
    for variant, res_dict in (("abs", results),):
        for d in DRIVERS:
            f = res_dict[d]
            ci = f.conf_int()
            for t in f.params.index:
                full.append({"outcome": variant, "driver": d, "term": t,
                             "coef": f.params[t], "se": f.bse[t], "z": f.tvalues[t],
                             "p": f.pvalues[t], "ci_low": ci.loc[t, 0], "ci_high": ci.loc[t, 1]})
    pd.DataFrame(full).to_csv(common.out_path(OUT, f"moderator_coefficients_full_{FIT_TAG}", RUNSET, PAPER, ".csv"), index=False)
    pd.DataFrame({
        "driver": [DSHORT[d] for d in DRIVERS],
        "mean_signed_pcorr": [baseline_signs[d] for d in DRIVERS],
        "positive_block_fraction": [baseline_pos_frac[d] for d in DRIVERS],
    }).to_csv(common.out_path(OUT, "driver_baseline_signs", RUNSET, PAPER, ".csv"), index=False)


# ── Heatmap with proper title ───────────────────────────────────
xlabels = [DPLAIN[d] for d in DRIVERS]
fig, ax = plt.subplots(figsize=(7.5, 7.8))
vmax = np.abs(coef).max()
im = ax.imshow(coef, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
ax.set_xticks(range(n_d))
ax.set_xticklabels(xlabels, fontsize=10, rotation=25, ha="right")
ax.set_yticks(range(n_p))
ax.set_yticklabels(labels, fontsize=12)
cbar = plt.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
cbar.set_label("Change in absolute partial correlation per SD of predictor" if PAPER
               else "coefficient (Δ|pcorr| per SD of predictor)", fontsize=8)

for i in range(n_p):
    for j in range(n_d):
        p = pval[i, j]
        m_ = "***" if p < 0.001 else ("**" if p < 0.01 else ("*" if p < 0.05 else ""))
        col = "white" if abs(coef[i, j]) > vmax * 0.6 else "black"
        ax.text(j, i, f"{coef[i, j]:+.3f}\n{m_}",
                ha="center", va="center", fontsize=6.5, color=col)

# Group separators
sep1 = len(STATIC_LABELS) - 0.5
sep2 = sep1 + len(type_labels)
ax.axhline(sep1, color="black", linewidth=1.0)
ax.axhline(sep2, color="black", linewidth=1.0)

if PAPER:
    ax.set_title("Moderator coefficients, block design W4h", fontsize=10)
elif CLEAN:
    ax.set_title("Mixed-effects moderator coefficients at w4h, outcome = |pcorr|",
                 fontsize=9)
else:
    ax.set_title("Mixed-effects moderator regression at w4h — outcome = |pcorr|\n"
                 "(coef sign = does moderator strengthen/weaken coupling magnitude; ***p<0.001, **p<0.01, *p<0.05)",
                 fontsize=9)

fig.tight_layout()
_p8 = (common.out_path(OUT, f"moderator_coefficients_{FIT_TAG}", RUNSET, PAPER) if (PAPER or RUNSET != common.DEFAULT_RUNSET)
       else OUT / "moderator_coefficients.png")
fig.savefig(_p8, dpi=200 if PAPER else 150, bbox_inches="tight")
print(f"saved {_p8}")
plt.close(fig)
if CLEAN or RUNSET != common.DEFAULT_RUNSET:
    sys.exit(0)


fig, ax = plt.subplots(figsize=(7.5, 7.8))
plt.close(fig)


# ── Text summary (|pcorr| primary) ─────────────────────────────
print("\n== |pcorr| significant coefficients (p<0.05) ==")
for i, lbl in enumerate(labels):
    parts = []
    for j, d in enumerate(DRIVERS):
        if pval[i, j] < 0.05:
            mk = "***" if pval[i, j] < 0.001 else ("**" if pval[i, j] < 0.01 else "*")
            parts.append(f"{DSHORT[d]} {coef[i, j]:+.3f}{mk}")
    print(f"  {lbl:>14}: " + (", ".join(parts) if parts else "(none)"))
