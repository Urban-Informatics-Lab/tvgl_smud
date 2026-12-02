"""Mean coupling profiles grouped by building type as overlaid radar plots.

Reads results/theta via common.mean_abs_R. Writes figures/type_radar_overlay_grid_<design>.png.
"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import common
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

META = "data/buildings.csv"

RUNSET, PAPER = common.parse_args()
CLEAN = "--clean" in sys.argv or PAPER
OUT = str(common.FIGURES) if CLEAN else str(common.FIGURES)
os.makedirs(OUT, exist_ok=True)

DRIVERS = ["temperature_c", "humidity", "wind_speed", "total_solar_received",
           "traffic_ml", "traffic_fr", "traffic_or"]
PCORR_COLS = [f"pcorr_{d}" for d in DRIVERS]
DRIVER_LABEL = common.DRIVER_NAME_WRAP    # canonical, see common.py

BUILDING_LABEL = {b: b for b in common.BUILDINGS}

TYPE_COLORS = common.TYPE_COLORS
TYPE_ORDER = ["Apartment", "Office", "Retail", "Warehouse"]


def _shades(base, n):
    """n distinguishable shades of one type hue, light to dark.

    """
    import matplotlib.colors as mcolors
    import colorsys
    h, l, s = colorsys.rgb_to_hls(*mcolors.to_rgb(base))
    if n == 1:
        return [base]
    lo, hi = max(l - 0.22, 0.18), min(l + 0.22, 0.82)
    return [mcolors.to_hex(colorsys.hls_to_rgb(h, hi - (hi - lo) * i / (n - 1), s))
            for i in range(n)]

from common import BUILDINGS

BLOCK_DESIGNS = ["24h", "8h", "4h", "w24h", "w8h", "w4h", "m24h", "m8h", "m4h", "m1h"]  # all 10; main report anchor is w4h


def _normalize_type(t):
    if not isinstance(t, str):
        return None
    t = t.strip()
    table = {
        "Multi-Family Residential": "Apartment",
        "Apartment": "Apartment",
        "Office": "Office",
        "Office Building": "Office",
        "Retail": "Retail",
        "Retail/Commercial": "Retail",
        "Warehouse": "Warehouse",
    }
    return table.get(t, None)


def load_data():
    meta = pd.read_csv(META)
    # Find alias column
    if "building" not in meta.columns:
        for c in meta.columns:
            if "building" in c.lower():
                meta = meta.rename(columns={c: "building"})
                break
    # Find type column
    type_col = "type" if "type" in meta.columns else \
        [c for c in meta.columns if "type" in c.lower()][0]
    meta["btype"] = meta[type_col].apply(_normalize_type)
    out = meta[["building", "btype"]]
    out["fig_rank"] = out["building"].map(
        {b: i for i, b in enumerate(common.FIGURE_ORDER)})
    return out.sort_values("fig_rank").drop(columns="fig_rank")\
              .reset_index(drop=True)


def get_subset(bs):
    """Block-mean |R| per building for one block design, from the run dirs.

    """
    rows = []
    for a in BUILDINGS:
        runs = common.find_runs(a, bs, RUNSET)
        if runs:
            m = common.mean_abs_R(runs[0])
            rows.append({"building": a, **{f"pcorr_{k}": v for k, v in m.items()}})
    if len(rows) != len(BUILDINGS):
        missing = sorted(set(BUILDINGS) - {r["building"] for r in rows})
        raise SystemExit(f"runset {RUNSET} design {bs}: missing runs for {missing}")
    return pd.DataFrame(rows)


def _radar_axes(ax, drivers, labels, max_r):
    n = len(drivers)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False).tolist()
    angles += angles[:1]
    ax.set_theta_offset(np.pi / 2)
    ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=12)
    ax.set_ylim(0, max_r * 1.1)
    if PAPER:
        step = 0.05
        ticks = [v for v in np.arange(step, max_r * 1.1, step)]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{v:.2f}" for v in ticks])
        ax.tick_params(axis="y", labelsize=9, colors="#555555")
    else:
        ax.tick_params(axis="y", labelsize=12)
    ax.grid(True, alpha=0.3)
    return angles


def _radar_plot(ax, vals, color, label, angles, alpha_fill=0.18, lw=1.6):
    vals = list(vals) + [vals[0]]
    ax.plot(angles, vals, color=color, linewidth=lw, label=label, alpha=0.95)
    ax.fill(angles, vals, color=color, alpha=alpha_fill)


def make_overlay_for_type(sub, meta, btype, bs, outpath):
    """One radar figure for one type, all that type's buildings overlaid."""
    merged = sub.merge(meta, on="building", how="left")
    type_sub = merged[merged["btype"] == btype]
    if len(type_sub) == 0:
        return False

    labels = [DRIVER_LABEL[d] for d in DRIVERS]
    vals_all = type_sub[PCORR_COLS].abs()
    max_r = float(np.nanmax(vals_all.values))

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(projection="polar"))
    angles = _radar_axes(ax, DRIVERS, labels, max_r)
    color = TYPE_COLORS.get(btype, "#666")

    for _, row in type_sub.iterrows():
        vals = [abs(row[c]) if pd.notna(row[c]) else 0.0 for c in PCORR_COLS]
        _radar_plot(ax, vals, color,
                    BUILDING_LABEL.get(row["building"], row["building"]), angles)

    ax.set_title(f"{btype} — 1Y y17 {bs} per-building radars (overlaid)\n|pcorr| by driver",
                 fontsize=11, pad=18)
    ax.legend(fontsize=9, loc="upper right", bbox_to_anchor=(1.30, 1.10))
    fig.tight_layout()
    fig.savefig(outpath, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return True


def make_overlay_grid(sub, meta, bs, outpath, titles=True, suptitle=True):
    """One figure, 1x4 grid: each subplot one type, that type's buildings overlaid.

    """
    merged = sub.merge(meta, on="building", how="left")
    labels = [DRIVER_LABEL[d] for d in DRIVERS]
    # Common max_r across all types for comparability
    max_r = float(np.nanmax(merged[PCORR_COLS].abs().values))

    fig, axes = plt.subplots(1, 4, figsize=(20, 5.5),
                             subplot_kw=dict(projection="polar"))
    for ax, btype in zip(axes, TYPE_ORDER):
        type_sub = merged[merged["btype"] == btype]
        angles = _radar_axes(ax, DRIVERS, labels, max_r)
        if len(type_sub) == 0:
            if titles:
                ax.set_title(f"{btype}\n(no buildings)", fontsize=11)
            continue
        palette = _shades(TYPE_COLORS.get(btype, "#666"), len(type_sub))
        for k, (_, row) in enumerate(type_sub.iterrows()):
            vals = [abs(row[c]) if pd.notna(row[c]) else 0.0 for c in PCORR_COLS]
            _radar_plot(ax, vals, palette[k],
                        BUILDING_LABEL.get(row["building"], row["building"]), angles)
        if titles:
            ax.set_title(f"{btype} (n={len(type_sub)})", fontsize=11, pad=18)
        if PAPER:
            ax.set_rlabel_position(180)
            ax.legend(fontsize=12, loc="upper center", bbox_to_anchor=(0.5, -0.12),
                      ncol=3, frameon=False)
            continue
        # notitle variant: larger legends sit higher (into the former title
        # band) so they clear the "humidity" axis label.
        anchor = (1.30, 1.16) if titles else (1.36, 1.22)
        ax.legend(fontsize=14, loc="upper right", bbox_to_anchor=anchor)
    if titles and suptitle:
        fig.suptitle(f"Per-building radars by type — 1Y y17 {bs}, |pcorr| by driver "
                     f"(shared radial scale)", fontsize=12, y=1.02)
    fig.tight_layout()
    fig.savefig(outpath, dpi=200 if PAPER else 140, bbox_inches="tight")
    plt.close(fig)
    return True


def main():
    meta = load_data()
    if PAPER and "--supp" in sys.argv:
        for bs in BLOCK_DESIGNS:
            sub = get_subset(bs)
            if len(sub) == 0:
                print(f"  {bs}: no data, skipping")
                continue
            outp = str(common.out_path(OUT, f"type_radar_overlay_grid_{bs}", RUNSET, PAPER))
            make_overlay_grid(sub, meta, bs, outp, suptitle=False)
            print(f"  saved {outp} ({len(sub)} buildings)")
        return
    if CLEAN:
        bs = "w4h"
        sub = get_subset(bs)
        outp = (str(common.out_path(OUT, f"type_radar_overlay_grid_{bs}", RUNSET, PAPER))
                if (PAPER or RUNSET != common.DEFAULT_RUNSET) else f"{OUT}/type_radar_overlay_grid_{bs}.png")
        assert len(sub) == len(BUILDINGS), len(sub)
        make_overlay_grid(sub, meta, bs, outp, suptitle=False)
        print(f"  saved {outp} ({len(sub)} buildings, clean)")
        return
    if RUNSET != common.DEFAULT_RUNSET:
        raise SystemExit("non-default run sets: use --clean or --paper (w4h grid only)")
    for bs in BLOCK_DESIGNS:
        sub = get_subset(bs)
        if len(sub) == 0:
            print(f"{bs}: no data, skipping")
            continue
        print(f"\n=== {bs} ({len(sub)} buildings) ===")
        # Per-type overlays
        for btype in TYPE_ORDER:
            ok = make_overlay_for_type(sub, meta, btype, bs,
                                       f"{OUT}/type_radar_overlay_{btype.lower()}_{bs}.png")
            if ok:
                print(f"  saved type_radar_overlay_{btype.lower()}_{bs}.png")
        # Combined grid
        make_overlay_grid(sub, meta, bs,
                          f"{OUT}/type_radar_overlay_grid_{bs}.png")
        print(f"  saved type_radar_overlay_grid_{bs}.png")


if __name__ == "__main__":
    main()
