"""Mean absolute partial correlation per driver and block design, averaged across buildings.

Reads results/theta via common.mean_abs_R. Writes figures/fleet_cascade.png and
figures/fleet_mean_abs_R.csv.
"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import common
import re
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import BUILDINGS

RUNSET, PAPER = common.parse_args()

OUT = Path(common.FIGURES)

DRIVERS = ["temperature_c", "humidity", "wind_speed", "total_solar_received",
           "traffic_ml", "traffic_fr", "traffic_or"]
DSHORT = common.DRIVER_SHORT
DXTICK = {b: b for b in common.BUILDINGS}
BS_ORDER = ["24h", "8h", "4h", "w24h", "w8h", "w4h", "m24h", "m8h", "m4h", "m1h"]

# ── Load fleet-level mean |pcorr| ────────────────────────────────
def _runset_frame():
    rows = []
    for a in BUILDINGS:
        for d in BS_ORDER:
            runs = common.find_runs(a, d, RUNSET)
            if not runs:
                print(f"MISSING {a} {d}"); continue
            m = common.mean_abs_R(runs[0])
            rows.append({"building": a, "bs": d, **{f"pcorr_{k}": v for k, v in m.items()}})
    return pd.DataFrame(rows)

sub = _runset_frame()
assert sub.groupby("bs")["building"].nunique().eq(len(BUILDINGS)).all(), "fleet incomplete"
assert len(sub) == len(BUILDINGS) * len(BS_ORDER), (
    f"expected {len(BUILDINGS) * len(BS_ORDER)} cells for runset {RUNSET}, got {len(sub)}"
)
pcorr_cols = [f"pcorr_{d}" for d in DRIVERS]
have_cols = [c for c in pcorr_cols if c in sub.columns]

sub_abs = sub.copy()
for c in have_cols:
    sub_abs[c] = sub_abs[c].abs()

grouped = sub_abs.groupby("bs")[have_cols].mean()
grouped = grouped.reindex([b for b in BS_ORDER if b in grouped.index])
grouped.columns = [DSHORT[c.replace("pcorr_", "")] for c in grouped.columns]

# ── Render heatmap ────────────────────────────────────────────────
def render_heatmap(vals_color, vals_text, cbar_label, title, outpath, vmax=None):
    """vals_color drives cell color; vals_text is what gets written in each cell."""
    fig, ax = plt.subplots(figsize=(9, 5.5))
    kwargs = {"aspect": "auto", "cmap": "YlOrRd", "vmin": 0}
    if vmax is not None:
        kwargs["vmax"] = vmax
    im = ax.imshow(vals_color, **kwargs)

    ax.set_xticks(np.arange(len(grouped.columns)))
    if PAPER:
        inv = {v: k for k, v in DSHORT.items()}
        ax.set_xticklabels([common.DRIVER_NAME_WRAP[inv[c]] for c in grouped.columns],
                           fontsize=11)
    else:
        ax.set_xticklabels([DXTICK.get(c, c) for c in grouped.columns], fontsize=11)
    ax.set_yticks(np.arange(len(grouped.index)))
    ax.set_yticklabels([common.design_label(b, PAPER) for b in grouped.index], fontsize=11)
    ax.set_xlabel("Driver", fontsize=12)
    ax.set_ylabel("Block design", fontsize=12)

    color_max = np.nanmax(vals_color)
    for i in range(vals_text.shape[0]):
        row_max = np.nanmax(vals_text[i])
        for j in range(vals_text.shape[1]):
            v_text = vals_text[i, j]
            v_col = vals_color[i, j]
            txt_color = "white" if v_col > 0.5 * color_max else "black"
            weight = "bold" if v_text == row_max else "normal"
            ax.text(j, i, f"{v_text:.3f}", ha="center", va="center",
                    color=txt_color, fontsize=13, fontweight=weight)


    cbar = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cbar.set_label(cbar_label, fontsize=11)
    cbar.ax.tick_params(labelsize=12)


    ax.set_title(title, fontsize=11, pad=10)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {outpath}")


vals = grouped.values

if PAPER:
    # Block-mean |R| across buildings; bold marks the strongest mean coupling per design.
    render_heatmap(
        vals_color=vals, vals_text=vals,
        cbar_label="Mean absolute partial correlation",
        title="Mean coupling by driver and block design",
        outpath=common.out_path(OUT, "fleet_cascade", RUNSET, PAPER),
    )
    pd.DataFrame(vals, index=grouped.index, columns=grouped.columns).to_csv(
        common.out_path(OUT, "fleet_mean_abs_R", RUNSET, PAPER, ".csv"))
    sys.exit(0)

# Variant 1: global colormap
render_heatmap(
    vals_color=vals,
    vals_text=vals,
    cbar_label="Mean |pcorr| (fleet avg, 13 buildings)",
    title="Fleet-average cascade: mean |pcorr| across 10 block designs × 7 drivers\n"
          "(bold cell = dominant driver at that design)",
    outpath=common.out_path(OUT, "fleet_cascade", RUNSET, PAPER),
)

# Variant 2: row-normalized colormap (each row's max = 1)
row_max = np.nanmax(vals, axis=1, keepdims=True)
vals_rownorm = vals / row_max
render_heatmap(
    vals_color=vals_rownorm,
    vals_text=vals,
    cbar_label="Relative dominance within each design (row max = 1)",
    title="Fleet-average cascade (row-normalized): which driver dominates at each design\n"
          "(color = share of that row's max; text = raw |pcorr|; bold = row max)",
    outpath=common.out_path(OUT, "fleet_cascade_rownorm", RUNSET, PAPER),
    vmax=1.0,
)
