"""Partial residual plot for significant static moderators at W4h.

Reads results/theta and data/buildings.csv. Writes
figures/partial_residual_height_m_total_solar_received_reml.png.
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

OUT = Path(common.FIGURES)

RUNSET, PAPER = common.parse_args()
USE_ML = "--ml" in sys.argv
if USE_ML:
    sys.argv.remove("--ml")
REML = not USE_ML
FIT_TAG = "reml" if REML else "ml"

STATIC_KEEP = ["year_built", "floor_area_sqft", "height_m", "tree_canopy_pct", "water_pct"]
DRIVERS = ["temperature_c", "humidity", "wind_speed", "total_solar_received",
           "traffic_ml", "traffic_fr", "traffic_or"]

# Predictor-driver pairs for partial residual plots.
MAIN_PANELS = [
    ("height_m",     "Height (m)",       "total_solar_received"),
]

SUPPL_ROWS = [
    ("year_built",       "Year built (year)",       ["temperature_c", "traffic_or", None]),
    ("floor_area_sqft", "Floor area (sq ft)",      ["traffic_fr",    "traffic_or", None]),
    ("height_m",         "Height (m)",              ["total_solar_received", "traffic_ml", None]),
    ("tree_canopy_pct",      "Tree canopy (%)",         ["temperature_c", "wind_speed", "traffic_fr"]),
    ("water_pct",    "Water coverage (%)",      ["wind_speed",    "traffic_or", None]),
]

DRIVER_SHORT = common.DRIVER_SHORT

TYPE_COLORS = common.TYPE_COLORS


# ── Load per-building metadata + drivers ─────────────────────────
m = pd.read_csv("data/buildings.csv")
static = (m[m["building"].isin(BUILDINGS)]
          [["building", "floor_area_sqft", "year_built", "height_m",
            "type"]].set_index("building"))
# Both are columns of data/buildings.csv already.
static["tree_canopy_pct"] = m.set_index("building")["tree_canopy_pct"]
static["water_pct"] = m.set_index("building")["water_pct"]
static = static.dropna(subset=STATIC_KEEP + ["type"])


def find_w4h(a):
    for r in common.find_runs(a, "w4h", RUNSET):
        pc, drv, bm = load_pcorr_series(r)
        if "total_solar_received" in drv and bm is not None:
            return pc, drv, bm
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
    pc, drv, bm = find_w4h(a)
    if pc is None:
        continue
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
        for d_idx, d in enumerate(drv):
            row[f"abspcorr_{d}"] = abs(pc[i, d_idx])
        rows.append(row)

df = pd.DataFrame(rows)
assert df["building"].nunique() == len(BUILDINGS)
df["hour_sin"] = np.sin(df["hour_bucket"] * 2 * np.pi / 6)
df["hour_cos"] = np.cos(df["hour_bucket"] * 2 * np.pi / 6)
df["month_sin"] = np.sin(df["month"] * 2 * np.pi / 12)
df["month_cos"] = np.cos(df["month"] * 2 * np.pi / 12)
for c in STATIC_KEEP:
    df[f"{c}_z"] = (df[c] - df[c].mean()) / df[c].std()


# ── Fit ───────────────────────────────────────────────────────────
Z_TERMS = [f"{c}_z" for c in STATIC_KEEP]
formula_rhs = (" + ".join(Z_TERMS) + " + C(type)"
               " + hour_sin + hour_cos + C(day_type)"
               " + month_sin + month_cos")

results = {}
for d in DRIVERS:
    y = f"abspcorr_{d}"
    df[y] = df[y].fillna(0)
    results[d] = smf.mixedlm(f"{y} ~ {formula_rhs}", df, groups=df["building"]).fit(reml=REML)


# ── Build one subplot ─────────────────────────────────────────────
def build_panel(ax, target_col, driver, xlabel):
    """
    Marginal partial-residual plot.
      partial_residual_i = y_i - X_fixed @ β_fixed + β_target · x_target,z,i
    (no random effect added back, so between-building variance is preserved.)
    """
    fit = results[driver]
    y_col = f"abspcorr_{driver}"
    target_z_col = f"{target_col}_z"

    X = fit.model.exog
    exog_names = list(fit.model.exog_names)
    beta_fixed = fit.fe_params.reindex(exog_names).values
    marginal_fit = X @ beta_fixed

    y_vals = df[y_col].values
    x_z = df[target_z_col].values
    beta_target = fit.fe_params[target_z_col]
    p_target = fit.pvalues[target_z_col]
    partial_resid = y_vals - marginal_fit + beta_target * x_z

    x_raw = df[target_col].values
    sd_raw = df[target_col].std()
    slope_raw = beta_target / sd_raw
    x_mean_raw = df[target_col].mean()
    intercept_raw = np.mean(partial_resid) - slope_raw * x_mean_raw

    # Background: 8112 dots (13 vertical columns)
    ax.scatter(x_raw, partial_resid, s=2, alpha=0.04, color="#666666",
               linewidths=0, zorder=1)

    # Per-building mean marker (colored by type; no labels or whiskers to keep 15-panel grid readable)
    df_local = df.copy()
    df_local["_pr"] = partial_resid
    for a, sub in df_local.groupby("building"):
        x_val = sub[target_col].iloc[0]
        y_mean = sub["_pr"].mean()
        color = TYPE_COLORS.get(sub["type"].iloc[0], "#888")
        ax.scatter([x_val], [y_mean], s=45, color=color, edgecolor="black",
                   linewidth=0.5, zorder=3)

    # Regression line from the moderator model
    x_line = np.linspace(x_raw.min(), x_raw.max(), 100)
    ax.plot(x_line, intercept_raw + slope_raw * x_line,
            color="black", linewidth=1.2, zorder=4)

    ax.axhline(0, color="#bbb", linewidth=0.4, linestyle="--", zorder=0)
    ax.set_xlabel(xlabel, fontsize=8)
    ax.set_ylabel("partial resid.", fontsize=8)
    stars = ("***" if p_target < 0.001 else "**" if p_target < 0.01
             else "*" if p_target < 0.05 else "n.s.")
    if PAPER:
        ax.set_ylabel("Partial residual", fontsize=8)
        ptxt = "p < 0.001" if p_target < 0.001 else f"p = {p_target:.2f}" if p_target >= 0.01 else f"p = {p_target:.3f}"
        ax.set_title(f"{xlabel.split(' (')[0].capitalize()} and {common.DRIVER_LABEL[driver].lower()} coupling\n"
                     f"coefficient {beta_target:+.3f} per SD, {ptxt}", fontsize=8.5)
    else:
        ax.set_title(f"{xlabel.split(' (')[0]}  →  |pcorr({DRIVER_SHORT[driver]})|\n"
                     f"β_z = {beta_target:+.3f} {stars}   (raw slope {slope_raw:+.4g})",
                     fontsize=8.5)
    ax.tick_params(labelsize=7)
    ax.grid(alpha=0.2)


def add_type_legend(fig, ncol=4):
    type_handles = [plt.Line2D([0], [0], marker="o", color="w", markerfacecolor=c,
                               markeredgecolor="black", markersize=8, label=t)
                    for t, c in TYPE_COLORS.items()]
    fig.legend(handles=type_handles, loc="lower center", ncol=ncol, fontsize=9,
               bbox_to_anchor=(0.5, -0.005), frameon=False)


# ── Individual PNGs for every (predictor × driver) combo ──────────
# One plot per file.
ALL_OUT = OUT / "partial_residuals_all"


n_saved = 0
if PAPER or RUNSET != common.DEFAULT_RUNSET:
    PLAIN_X = {"height_m": "Height (m)"}
    for target, _, driver in MAIN_PANELS:
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        build_panel(ax, target, driver, PLAIN_X[target])
        add_type_legend(fig, ncol=4)
        fig.tight_layout(rect=[0, 0.06, 1, 1])
        outpath = common.out_path(ALL_OUT, f"partial_residual_{target}_{driver}_{FIT_TAG}", RUNSET, True)
        fig.savefig(outpath, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print("saved", outpath)
    sys.exit(0)
for target, xlabel, drivers in SUPPL_ROWS:
    for driver in drivers:
        if driver is None: continue
        fig, ax = plt.subplots(figsize=(5.2, 4.2))
        build_panel(ax, target, driver, xlabel)
        add_type_legend(fig, ncol=4)
        fig.tight_layout(rect=[0, 0.06, 1, 1])
        outpath = ALL_OUT / f"partial_residual_{target}_{driver}.png"
        fig.savefig(outpath, dpi=140, bbox_inches="tight")
        plt.close(fig)
        n_saved += 1
print(f"saved {n_saved} individual PNGs under {ALL_OUT}/")


# Sanity check
print("\nSlopes (raw units):")
for target, xlabel, drivers in SUPPL_ROWS:
    for driver in drivers:
        if driver is None: continue
        fit = results[driver]
        beta_z = fit.fe_params[f"{target}_z"]
        sd_raw = df[target].std()
        slope_raw = beta_z / sd_raw
        print(f"  {target:18} vs |pcorr({driver:22})|  β_z = {beta_z:+.4f}   β_raw = {slope_raw:+.5g}")
