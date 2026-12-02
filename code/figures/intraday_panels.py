"""Annual dominant-driver ribbons and seasonal intraday coupling profiles at W4h.

Reads results/theta and results/blocks via common.load_pcorr_series. Writes
figures/ribbon_<Building>_w4h.png and figures/intraday_w4h_<Building>.png.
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

from common import load_pcorr_series, DRIVER_COLORS


RUNSET, PAPER = common.parse_args()
CLEAN = "--clean" in sys.argv or PAPER
if "--clean" in sys.argv:
    sys.argv.remove("--clean")
OUT = Path(str(common.FIGURES) if CLEAN
           else str(common.FIGURES))
OUT.mkdir(parents=True, exist_ok=True)
DISPLAY_NAME = {b: b for b in common.BUILDINGS}


def _title_name(alias):
    return DISPLAY_NAME.get(alias, alias) if PAPER else alias


def _save(fig, stem):
    path = (common.out_path(OUT, stem, RUNSET, PAPER) if (PAPER or RUNSET != common.DEFAULT_RUNSET)
            else OUT / f"{stem}.png")
    fig.savefig(path, dpi=200 if PAPER else 140, bbox_inches="tight")
    return path

DSHORT = common.DRIVER_SHORT

DLEGEND = common.DRIVER_NAME              # canonical, see common.py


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


# ── Ribbon: the dominant driver through the year ─────────────────
# Rolling window per design (block units). Titles say "≈ 1-week" when the
# blocks are chronological days/weeks; for m1h where blocks are (month × day_type
# × hour) the analogy doesn't hold, so we just say "rolling N-block window".
SMOOTH_BY_DESIGN = {"24h": 7, "w4h": 12, "m1h": 11}
WEEK_ANALOGY = {"24h": "≈ 1-week", "w4h": "≈ 1-week"}


def _find_run(alias, design):
    runs = common.find_runs(alias, design, RUNSET)
    for r in runs:
        pcorr, drivers, bm = load_pcorr_series(r)
        if "total_solar_received" in drivers:
            return pcorr, drivers, bm
    return None, None, None


def _month_ticks(bm, n_blocks, design):
    """(block_index, month) tick positions for x-axis."""
    ticks = []
    prev = None
    if design == "24h":
        dates = pd.date_range("2017-01-01", periods=n_blocks, freq="D")
        for i, d in enumerate(dates):
            if d.month != prev:
                ticks.append((i, d.month))
                prev = d.month
        return ticks
    if design == "m1h":
        for i, p in enumerate(bm["period"]):
            mo = int(str(p).split("M")[1])
            if mo != prev:
                ticks.append((i, mo))
                prev = mo
        return ticks
    if design == "w4h":
        for i, p in enumerate(bm["period"]):
            mo = week_to_month(p)
            if mo != prev and mo is not None:
                ticks.append((i, mo))
                prev = mo
        return ticks
    return ticks


# Only filter blocks where every driver's |pcorr| is (essentially) zero —
# TVGL's L1 penalty can drive the whole precision-matrix row to sparse zeros
# in silent blocks (e.g. nights, weekends with no coupling to any driver).
# In that case, argmax defaults to index 0 (which is `temperature_c` in our
# driver order) and produces spurious "temperature wins" that are actually
# no signal at all. We do NOT filter blocks with a small non-zero max —
# ranking is meaningful even at small magnitudes; only true-zero blocks
# have an undefined ranking.
ZERO_EPS = 1e-6
NO_SIGNAL_COLOR = "#e8e8e8"


def gen_ribbon(alias, design="w4h"):
    pcorr, drivers, bm = _find_run(alias, design)
    if pcorr is None:
        print(f"skip ribbon {alias} @ {design}"); return
    smooth_w = SMOOTH_BY_DESIGN.get(design, 12)
    abs_p = np.abs(pcorr)
    top1 = np.argmax(abs_p, axis=1)
    max_p = abs_p.max(axis=1)
    has_signal = max_p > ZERO_EPS
    n = len(top1)

    ind = np.zeros((n, len(drivers)))
    for i, t in enumerate(top1):
        if has_signal[i]:
            ind[i, t] = 1.0
    # Blocks with all-zero |pcorr| contribute 0 → the sum at that column
    # will be <1 after smoothing; the gap up to 1.0 shows through as the
    # NO_SIGNAL_COLOR background.
    if smooth_w > 1:
        ind = pd.DataFrame(ind, columns=drivers).rolling(
            smooth_w, center=True, min_periods=1).mean().values

    fig, ax = plt.subplots(figsize=(11, 2.6))
    ax.set_facecolor(NO_SIGNAL_COLOR)
    bottoms = np.zeros(n)
    for d_idx, d in enumerate(drivers):
        color = DRIVER_COLORS.get(d, "#666")
        ax.fill_between(range(n), bottoms, bottoms + ind[:, d_idx],
                        color=color, alpha=0.9, linewidth=0,
                        label=DLEGEND.get(d, d))
        bottoms += ind[:, d_idx]

    ticks = _month_ticks(bm, n, design)
    ax.set_xlim(0, n - 1)
    ax.set_ylim(0, 1.0)
    ax.set_xticks([t[0] for t in ticks])
    ax.set_xticklabels([pd.Timestamp(2017, t[1], 1).strftime("%b") for t in ticks],
                       fontsize=8)
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["0", "1"], fontsize=8)
    ax.set_ylabel("Dominant-driver share" if PAPER else "top-1 driver share", fontsize=8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    window_note = WEEK_ANALOGY.get(design)
    window_str = f"rolling {smooth_w}-block {window_note} window" if window_note \
                 else f"rolling {smooth_w}-block window"
    silent_pct = 100 * (~has_signal).mean()
    if CLEAN:
        ax.set_title(f"{_title_name(alias)} · {common.design_label(design, PAPER)}", fontsize=10)
    else:
        ax.set_title(f"{alias} — top-1 driver ribbon at {design} "
                     f"({window_str}; gray = all-zero blocks, "
                     f"{silent_pct:.0f}% of the year)",
                     fontsize=10)
    # Legend includes "no signal" entry
    handles, labels = ax.get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color=NO_SIGNAL_COLOR))
    labels.append("no coupling")
    ax.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, -0.22),
              ncol=8, fontsize=8, frameon=False,
              handlelength=1, handleheight=0.6)

    fig.tight_layout()
    _save(fig, f"ribbon_{alias}_{design}")
    plt.close(fig)
    print(f"saved ribbon_{alias}_{design}.png (silent: {silent_pct:.1f}%)")


# ── Intraday: the coupling by hour of day ────────────────────────
SEASON_MAP = {12: "Winter", 1: "Winter", 2: "Winter",
              6: "Summer", 7: "Summer", 8: "Summer"}


def gen_intraday(alias):
    pcorr, drivers, bm = find_w4h(alias)
    if pcorr is None:
        print(f"skip intraday {alias}"); return
    bm = bm.reset_index(drop=True).copy()
    bm["month"] = bm["period"].apply(week_to_month)
    bm["season"] = bm["month"].map(SEASON_MAP)

    fig, axes = plt.subplots(2, 2, figsize=(7.5, 5.0), sharex=True, sharey=True)
    seasons = ["Summer", "Winter"]
    day_types = ["weekday", "weekend"]
    hour_buckets = sorted(bm["hour_bucket"].unique())
    hour_labels = [f"{h*4:02d}-{(h+1)*4:02d}" for h in hour_buckets]

    for r, season in enumerate(seasons):
        for c, dt in enumerate(day_types):
            ax = axes[r, c]
            mask = (bm["season"] == season) & (bm["day_type"] == dt)
            idx = bm[mask].index.values
            for d_idx, d in enumerate(drivers):
                vals = pcorr[idx, d_idx]
                bkts = bm.loc[idx, "hour_bucket"].values
                bucket_mean = np.array([np.nanmean(vals[bkts == h]) for h in hour_buckets])
                bucket_std = np.array([np.nanstd(vals[bkts == h]) for h in hour_buckets])
                color = DRIVER_COLORS.get(d, "#666")
                ax.plot(hour_buckets, bucket_mean, "o-", color=color,
                        markersize=3.5, linewidth=1.2, label=DLEGEND.get(d, d))
                ax.fill_between(hour_buckets,
                                bucket_mean - bucket_std, bucket_mean + bucket_std,
                                color=color, alpha=0.12, linewidth=0)
            ax.axhline(0, color="black", linewidth=0.5, alpha=0.5)
            ax.set_xticks(hour_buckets)
            ax.set_xticklabels(hour_labels, fontsize=9)
            ax.tick_params(axis="y", labelsize=9)
            ax.set_title(f"{season} · {dt}", fontsize=9)
            ax.grid(alpha=0.2, linewidth=0.4)

    ylab = "Partial correlation" if PAPER else "signed pcorr"
    xlab = "Hour of day" if PAPER else "4-hour bucket"
    axes[0, 0].set_ylabel(ylab, fontsize=11)
    axes[1, 0].set_ylabel(ylab, fontsize=11)
    axes[1, 0].set_xlabel(xlab, fontsize=11)
    axes[1, 1].set_xlabel(xlab, fontsize=11)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.04),
               ncol=7, fontsize=10, frameon=False, handlelength=1,
               handletextpad=0.3, columnspacing=0.7)

    if CLEAN:
        fig.suptitle(f"{_title_name(alias)} · {common.design_label('w4h', PAPER)}", fontsize=10, y=1.10)
    else:
        fig.suptitle(f"{alias} — signed pcorr(driver, energy) at w4h "
                     f"(mean ± 1 SD across weeks in season)",
                     fontsize=10, y=1.10)
    fig.tight_layout(rect=[0, 0, 1, 1])
    _save(fig, f"intraday_w4h_{alias}")
    plt.close(fig)
    print(f"saved intraday_w4h_{alias}.png")


if __name__ == "__main__":
    if len(sys.argv) > 1:
        for spec in sys.argv[1:]:
            alias, design = spec.split(":")
            if design == "intraday":
                gen_intraday(alias)
            else:
                gen_ribbon(alias, design)
        sys.exit(0)
    if CLEAN:
        from common import BUILDINGS
        for a in BUILDINGS:
            gen_ribbon(a, "w4h")
            gen_intraday(a)
        gen_ribbon("OffJ", "24h")
        gen_ribbon("OffJ", "m1h")
        sys.exit(0)
    # The signature design, for the buildings the paper looks at one by one
    for a in ["OffA", "AptC", "WhsF"]:
        gen_ribbon(a, "w4h")
    # OffA at the two extremes: a day-sliced design against one pooled by month
    gen_ribbon("OffA", "24h")
    gen_ribbon("OffA", "m1h")
    # The intra-day panels
    for a in ["OffA", "AptC", "RetC", "WhsF"]:
        gen_intraday(a)
