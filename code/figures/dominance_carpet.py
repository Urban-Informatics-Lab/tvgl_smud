"""Dominant driver per block for one building across all ten block designs.

Reads results/theta via common.load_pcorr_series. Writes figures/dominance_carpet_<Building>.png.
Blocks where every coupling is zero are drawn in neutral gray.
"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import common
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

from common import load_pcorr_series, DRIVER_COLORS

RUNSET, PAPER = common.parse_args()
ALIASES = [a for a in sys.argv[1:] if not a.startswith("-")] or ["OffJ"]
# --at DESIGN: one figure with the 13 buildings as rows, read at that design,
# instead of one figure per building with the ten designs as rows.
AT = None

for i, a in enumerate(sys.argv):
    if a == "--at" and i + 1 < len(sys.argv):
        AT = sys.argv[i + 1]
        ALIASES = [x for x in ALIASES if x != AT]
OUT = Path("figures" if PAPER else str(common.FIGURES))
OUT.mkdir(parents=True, exist_ok=True)

DESIGNS = ["24h", "8h", "4h", "w24h", "w8h", "w4h", "m24h", "m8h", "m4h", "m1h"]
LABEL = common.DESIGN_LABEL
SLICE_H = {"24h": 24, "8h": 8, "4h": 4, "w24h": 24, "w8h": 8, "w4h": 4,
           "m24h": 24, "m8h": 8, "m4h": 4, "m1h": 1}
PLAIN = common.DRIVER_NAME                # canonical, see common.py
SILENT = "#dddddd"
BUILDING_LABEL = {b: b for b in common.BUILDINGS}


def fleet_order():
    """The 13 buildings, ordered by land use type, as the other figures order them."""
    from common import BUILDINGS
    m = pd.read_csv("data/buildings.csv")
    m = m[m["building"].isin(BUILDINGS)].copy()
    rank = {t: i for i, t in enumerate(["Apartment", "Office", "Retail", "Warehouse"])}
    m["r"] = m["type"].map(rank)
    return list(m.sort_values(["r", "building"])["building"])


def dominance_by_block(alias, design):
    """The dominant driver of each block, in block order. -1 marks a silent block.

    The x axis is the block sequence, not the clock: every block gets equal width,
    so the share of a row a driver occupies is its share of blocks, which is what
    the entropy criterion counts. Painting by hour instead would weight a
    pooled block by how many hours it holds -- a W4h weekday block covers 20 hours
    and its weekend block 8 -- and the picture would then disagree with the
    statistic. The ribbon plots are indexed the same way.
    """
    runs = common.find_runs(alias, design, RUNSET)
    if not runs:
        return None
    for run in runs:
        pcorr, drivers, bm = load_pcorr_series(run)
        if "total_solar_received" in drivers:
            break
    else:
        return None
    mag = np.abs(pcorr)
    dom = np.where(mag.max(axis=1) > 0, mag.argmax(axis=1), -1)
    return dom, drivers


def carpet(alias=None, at=None):
    """Rows are the ten designs for one building, or the 13 buildings at one design."""
    if at is None:
        pairs = [(alias, d) for d in DESIGNS]
        ylabels, ylab = [LABEL[d] for d in DESIGNS], "Block design"
        title = f"Dominant driver in every block, {BUILDING_LABEL.get(alias, alias)}"
        stem = f"dominance_carpet_{alias}"
    else:
        order = fleet_order()
        pairs = [(a, at) for a in order]
        ylabels, ylab = [BUILDING_LABEL.get(a, a) for a in order], "Building"
        title = f"Dominant driver in every block at {LABEL[at]}"
        stem = f"dominance_carpet_fleet_{at}"

    rows, drivers = [], None
    for a, d in pairs:
        got = dominance_by_block(a, d)
        if got is None:
            print(f"  skip {a} {d}: no run")
            rows.append(np.array([-1])); continue
        seq, drivers = got
        rows.append(seq)

    order = [d for d in PLAIN if d in drivers]
    remap = {drivers.index(d): k for k, d in enumerate(order)}
    cmap = ListedColormap([DRIVER_COLORS[d] for d in order] + [SILENT])

    fig, ax = plt.subplots(figsize=(13, 0.42 * len(rows) + 1.1))
    for r, seq in enumerate(rows):
        shown = np.full(len(seq), len(order))
        for src, dst in remap.items():
            shown[seq == src] = dst
        ax.imshow(shown[None, :], aspect="auto", interpolation="nearest", cmap=cmap,
                  vmin=0, vmax=len(order), extent=[0, 1, r + 0.5, r - 0.5])
    ax.set_xlim(0, 1)
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(ylabels, fontsize=10)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["first block", "last block"], fontsize=9)
    ax.set_xlabel("Block sequence", fontsize=10)
    ax.set_ylabel(ylab, fontsize=10)
    ax.set_title(title, fontsize=11)
    handles = [Patch(facecolor=DRIVER_COLORS[d], label=PLAIN[d]) for d in order]
    handles.append(Patch(facecolor=SILENT, label="no coupling"))
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncol=8, frameon=False, fontsize=9)
    fig.tight_layout()
    out = common.out_path(OUT, stem, RUNSET, PAPER) if PAPER else OUT / f"{stem}.png"
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"saved {out}")


if AT:
    print(f"fleet at {AT}")
    carpet(at=AT)
for a in ALIASES:
    print(a)
    carpet(alias=a)
