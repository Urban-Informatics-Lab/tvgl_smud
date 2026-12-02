"""Per-building dominant driver and dominance entropy grids across block designs.

Reads results/theta via common.load_pcorr_series. Writes figures/dominant_driver_grid.png
and figures/entropy_heatmap.png.
"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import common
import glob
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from common import BUILDINGS
from common import load_pcorr_series, DRIVER_COLORS


RUNSET, PAPER = common.parse_args()
CLEAN = "--clean" in sys.argv or PAPER
OUT = Path(str(common.FIGURES) if CLEAN
           else str(common.FIGURES))
OUT.mkdir(parents=True, exist_ok=True)
DESIGNS = common.DESIGNS
XLABELS = [common.design_label(d, PAPER) for d in DESIGNS]

# Display alias mapping (report figures only)

BUILDING_LABEL = {b: b for b in common.BUILDINGS}

DSHORT = common.DRIVER_SHORT


def find_run(alias, design):
    runs = common.find_runs(alias, design, RUNSET)
    for r in runs:
        pcorr, drivers, bm = load_pcorr_series(r)
        if "total_solar_received" in drivers:
            return pcorr, drivers
    return None, None


# ── Load metadata for type ordering ──────────────────────────────
m = pd.read_csv("data/buildings.csv")
m = m[m["building"].isin(BUILDINGS)].copy()
type_order = ["Apartment", "Office", "Retail", "Warehouse"]
m["type_rank"] = m["type"].map({t: i for i, t in enumerate(type_order)})
m["fig_rank"] = m["building"].map({b: i for i, b in enumerate(common.FIGURE_ORDER)})
m = m.sort_values("fig_rank").reset_index(drop=True)
ordered_aliases = list(m["building"])
ordered_types = list(m["type"])
disp_labels = [BUILDING_LABEL.get(a, a) for a in ordered_aliases]

# Separator positions between types
sep_pos = []
for i in range(1, len(ordered_types)):
    if ordered_types[i] != ordered_types[i - 1]:
        sep_pos.append(i)


# ── Compute dominant + entropy per cell ──────────────────────────
# Filter out all-zero blocks: argmax over a fully-sparse row defaults to
# index 0 (temperature_c in our driver order), producing spurious
# "temperature wins". Blocks with any non-zero pcorr are kept regardless
# of magnitude — ranking is meaningful there, magnitudes are not
# comparable across designs.
ZERO_EPS = 1e-6


def top1_and_entropy(pcorr, drivers):
    """Most frequently dominant driver (ties broken by block-mean |R|) and entropy."""
    s = common.dominance_summary(pcorr, drivers)
    if s["dominant"] is None:
        return None, np.nan, np.nan, 100.0, False, np.nan
    abs_p = np.abs(pcorr)
    kept = abs_p[abs_p.max(axis=1) > ZERO_EPS]
    mean_abs = float(np.mean(kept.max(axis=1)))
    return (s["dominant"], mean_abs, s["dominance_entropy"], s["silent_pct"],
            s["tie"], s["share"])


dom_driver = {}
dom_mag = {}
entropy = {}
silent = {}
tie = {}
share = {}
PAPER_NAME = {}
for a in ordered_aliases:
    for d in DESIGNS:
        pcorr, drivers = find_run(a, d)
        if pcorr is None:
            dom_driver[(a, d)] = None
            dom_mag[(a, d)] = np.nan
            entropy[(a, d)] = np.nan
            silent[(a, d)] = np.nan
            continue
        top_name, mag, H, silent_pct, is_tie, shr = top1_and_entropy(pcorr, drivers)
        tie[(a, d)] = is_tie
        share[(a, d)] = shr
        dom_driver[(a, d)] = DSHORT.get(top_name, top_name) if top_name else None
        if PAPER and top_name:
            PAPER_NAME[DSHORT.get(top_name, top_name)] = common.DRIVER_LABEL.get(top_name, top_name)
        dom_mag[(a, d)] = mag
        entropy[(a, d)] = H
        silent[(a, d)] = silent_pct


# ── Panel 1: dominant driver grid ───────────────────────────────
COLOR_BY_SHORT = {DSHORT[k]: v for k, v in DRIVER_COLORS.items() if k in DSHORT}

fig, ax = plt.subplots(figsize=(14, 7))
n_a, n_d = len(ordered_aliases), len(DESIGNS)
for i, a in enumerate(ordered_aliases):
    for j, dsn in enumerate(DESIGNS):
        drv = dom_driver.get((a, dsn))
        mag = dom_mag.get((a, dsn))
        if drv is None:
            ax.add_patch(Rectangle((j, i), 1, 1, facecolor="#eeeeee",
                                    edgecolor="white", linewidth=0.4))
            continue
        color = COLOR_BY_SHORT.get(drv, "#666")
        ax.add_patch(Rectangle((j, i), 1, 1, facecolor=color,
                                edgecolor="white", linewidth=0.4, alpha=0.85))
        s_pct = silent.get((a, dsn), 0)
        if PAPER:
            ax.text(j + 0.5, i + 0.5, f"{PAPER_NAME.get(drv, drv)}\n{share[(a, dsn)]:.0f}%",
                    ha="center", va="center", fontsize=9, color="white")
        else:
            ax.text(j + 0.5, i + 0.5, f"{drv}\n{mag:.2f}\n({s_pct:.0f}% ∅)",
                    ha="center", va="center", fontsize=7.5, color="white")
ax.set_xlim(0, n_d)
ax.set_ylim(0, n_a)
ax.invert_yaxis()
ax.set_xticks(np.arange(n_d) + 0.5)
ax.set_xticklabels(XLABELS, fontsize=9)
ax.set_yticks(np.arange(n_a) + 0.5)
ax.set_yticklabels(disp_labels, fontsize=9, fontweight="bold")
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xlabel("Block design" if PAPER else "block design", fontsize=10)
if PAPER:
    ax.set_title("Most frequently dominant driver by building and block design", fontsize=10, pad=8)
elif CLEAN:
    ax.set_title("Dominant driver per (building, block design)", fontsize=10, pad=8)
else:
    ax.set_title("Dominant driver per (building, block design): 13 strict Tier 1, 1Y y17. "
                 "Cell shows top-1 driver, mean |pcorr| of the winner in non-zero blocks, "
                 "and % of blocks that were all-zero (∅).",
                 fontsize=10, pad=8)
fig.tight_layout()
fig.savefig(common.out_path(OUT, "dominant_driver_grid", RUNSET, PAPER) if (PAPER or RUNSET != common.DEFAULT_RUNSET)
            else OUT / "dominant_driver_grid.png", dpi=200 if PAPER else 140, bbox_inches="tight")
plt.close(fig)
print("saved dominant_driver_grid.png")


# ── Panel 2: entropy heatmap ────────────────────────────────────
mat = np.array([[entropy[(a, d)] for d in DESIGNS] for a in ordered_aliases])

fig, ax = plt.subplots(figsize=(14, 7))
im = ax.imshow(mat, cmap="viridis", aspect="auto")
for i in range(n_a):
    for j in range(n_d):
        v = mat[i, j]
        if np.isnan(v):
            continue
        ax.text(j, i, f"{v:.2f}",
                ha="center", va="center", fontsize=13.5,
                color="white" if v < mat[~np.isnan(mat)].max() * 0.65 else "black")


ax.set_xticks(range(n_d))
ax.set_xticklabels(XLABELS, fontsize=9)
ax.set_yticks(range(n_a))
ax.set_yticklabels(disp_labels, fontsize=11, fontweight="bold")
cbar = plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
cbar.set_label("Entropy (bits)" if PAPER else "H (bits)", fontsize=11)

ax.set_xlabel("Block design" if PAPER else "block design", fontsize=10)
if PAPER:
    ax.set_title("Entropy by building and block design", fontsize=10, pad=8)
elif CLEAN:
    ax.set_title("Shannon entropy of the top-1 driver per (building, block design)",
                 fontsize=10, pad=8)
else:
    ax.set_title("Cascade diversity per (building, block design): Shannon entropy of "
                 "top-1 driver across NON-ZERO blocks (higher = more mixed). "
                 "Cells annotated with H (bits).",
                 fontsize=10, pad=8)
fig.tight_layout()
fig.savefig(common.out_path(OUT, "entropy_heatmap", RUNSET, PAPER) if (PAPER or RUNSET != common.DEFAULT_RUNSET)
            else OUT / "entropy_heatmap.png", dpi=200 if PAPER else 140, bbox_inches="tight")
plt.close(fig)
print("saved entropy_heatmap.png")
