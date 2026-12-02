"""Shannon entropy of the dominant-driver sequence across block designs.

Reads results/theta via common.load_pcorr_series. Writes figures/entropy_by_design.png,
figures/entropy_by_design.csv, and figures/entropy_by_building_design.csv.
"""
from __future__ import annotations
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import common
import json
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import BUILDINGS, BLOCK_DESIGNS

RUNSET, PAPER = common.parse_args()

OUT = Path("figures")
OUT.mkdir(parents=True, exist_ok=True)

DESIGNS = list(BLOCK_DESIGNS.keys())  # 10 designs
FLEET = BUILDINGS
CLEAN = "--clean" in sys.argv
DRIVERS_EXPECTED = ["temperature_c", "humidity", "wind_speed",
                    "total_solar_received", "traffic_ml", "traffic_fr",
                    "traffic_or"]


def find_run_dir(alias, design):
    runs = common.find_runs(alias, design, RUNSET)
    return Path(runs[0]) if runs else None


def shannon_entropy(vec: np.ndarray) -> float:
    """H = -sum p_j log p_j on |vec| normalized to a probability vector.
    Uses natural log; returns 0 if all zero."""
    abs_v = np.abs(vec)
    s = abs_v.sum()
    if s <= 1e-12:
        return 0.0
    p = abs_v / s
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def load_run_pcorr_vectors(path: Path) -> tuple:
    """Block-averaged |pcorr(energy, .)|, the per-block entropies, and the count.

    Returns (avg_abs_pcorr, per_block_entropies, n_blocks, variables, dominance_entropy).
    """
    pcorr, drivers, _ = common.load_pcorr_series(path)
    V = np.abs(pcorr)
    avg_abs = V.mean(axis=0)
    per_block_H = np.array([shannon_entropy(row) for row in V])
    H_dom = common.dominance_summary(pcorr, drivers)["dominance_entropy"]
    return avg_abs, per_block_H, len(pcorr), ["energy_kWh"] + drivers, H_dom


def n_over_p(path: Path, n_vars: int) -> float:
    """Mean samples per block divided by the number of variables."""
    blocks = common.RESULTS / "blocks" / f"{Path(path).stem}.csv"
    return float(pd.read_csv(blocks)["block_size"].mean()) / n_vars


def main():
    rows = []
    for alias in FLEET:
        for design in DESIGNS:
            run_dir = find_run_dir(alias, design)
            if run_dir is None:
                print(f"MISSING run dir for {alias} × {design}")
                continue
            avg_abs, per_block_H, n_blocks, features, H_dom = load_run_pcorr_vectors(run_dir)
            if avg_abs is None or n_blocks == 0:
                print(f"NO THETAS for {alias} × {design}")
                continue
            H_avg_of_avg = shannon_entropy(avg_abs)
            H_mean_per_block = per_block_H.mean() if len(per_block_H) else np.nan
            rows.append({
                "building": alias, "design": design,
                "n_blocks": n_blocks,
                "n_drivers": len(avg_abs),
                "H_avg_pcorr": H_avg_of_avg,
                "H_mean_perblock": H_mean_per_block,
                # paper names (bits): coupling entropy = entropy of block-mean |R|;
                # dominance entropy = entropy of per-block dominant-driver counts
                "coupling_entropy_bits": H_avg_of_avg / np.log(2),
                "dominance_entropy_bits": H_dom,
                "n_over_p": n_over_p(run_dir, len(features)),
            })
    df = pd.DataFrame(rows)
    df.to_csv(common.out_path(OUT, "entropy_by_building_design", RUNSET, PAPER, ".csv"), index=False)
    print(f"loaded {len(df)} (alias × design) cells")

    # Aggregate fleet-mean entropy per design
    agg = df.groupby("design").agg(
        H_avg_pcorr_mean=("H_avg_pcorr", "mean"),
        H_avg_pcorr_std=("H_avg_pcorr", "std"),
        H_mean_perblock_mean=("H_mean_perblock", "mean"),
        H_mean_perblock_std=("H_mean_perblock", "std"),
        n_bldg=("building", "nunique"),
        n_blocks=("n_blocks", "mean"),
        n_over_p=("n_over_p", "mean"),
        coupling_entropy_bits_mean=("coupling_entropy_bits", "mean"),
        coupling_entropy_bits_std=("coupling_entropy_bits", "std"),
        dominance_entropy_bits_mean=("dominance_entropy_bits", "mean"),
        dominance_entropy_bits_std=("dominance_entropy_bits", "std"),
    ).reindex(DESIGNS)
    agg["coupling_entropy_pct_of_max"] = 100 * agg["coupling_entropy_bits_mean"] / np.log2(7)
    agg.to_csv(common.out_path(OUT, "entropy_by_design", RUNSET, PAPER, ".csv"))
    print("=== fleet-averaged entropy per design ===")
    print(agg[["H_avg_pcorr_mean", "H_avg_pcorr_std",
               "H_mean_perblock_mean", "n_bldg", "n_over_p"]])

    if PAPER:
        plot_paper(agg)
        return

    # Reference: max entropy for 7 uniformly distributed drivers
    max_H = np.log(7)

    # --- Figure ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Panel A: entropy vs design (ordered by convention)
    ax = axes[0]
    x = np.arange(len(DESIGNS))
    ax.errorbar(x, agg["H_avg_pcorr_mean"], yerr=agg["H_avg_pcorr_std"],
                fmt="o-", capsize=4, color="#2c3e50", lw=1.5,
                label="H(mean |pcorr|), fleet average")
    ax.errorbar(x, agg["H_mean_perblock_mean"], yerr=agg["H_mean_perblock_std"],
                fmt="s--", capsize=4, color="#e67e22", lw=1.2, alpha=0.7,
                label="mean H(per-block |pcorr|)")
    ax.axhline(max_H, color="#888", linestyle=":", label=f"max H = ln 7 ≈ {max_H:.3f}")
    ax.set_xticks(x)
    ax.set_xticklabels(DESIGNS, rotation=25, ha="right")
    for i, d in enumerate(DESIGNS):
        if d == "w4h":
            ax.axvline(i, color="#c0392b", alpha=0.35, lw=2, zorder=0)
    ax.set_ylabel("Shannon entropy of |pcorr(energy, driver)| distribution")
    ax.set_title("Signature block selection via Shannon entropy" if CLEAN else
                 "Signature-block selection via Shannon entropy\n"
                 f"BUILDINGS fleet (n = {agg['n_bldg'].iloc[0]}), 7 drivers")
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, alpha=0.3)

    # Panel B: entropy vs log(N/P)
    ax = axes[1]
    for i, d in enumerate(DESIGNS):
        ax.errorbar(agg["n_over_p"].iloc[i], agg["H_avg_pcorr_mean"].iloc[i],
                    yerr=agg["H_avg_pcorr_std"].iloc[i],
                    fmt="o", capsize=4,
                    color=("#c0392b" if d == "w4h" else "#2c3e50"),
                    markersize=(11 if d == "w4h" else 7))
        ax.annotate(d, (agg["n_over_p"].iloc[i], agg["H_avg_pcorr_mean"].iloc[i]),
                    xytext=(6, 4), textcoords="offset points", fontsize=9,
                    color=("#c0392b" if d == "w4h" else "#333"))
    ax.set_xscale("log")
    ax.axhline(max_H, color="#888", linestyle=":", label=f"max H = ln 7")
    ax.set_xlabel("N / P (log scale)")
    ax.set_ylabel("Fleet-mean Shannon entropy")
    ax.set_title("Entropy vs sample-to-parameter ratio\n"
                 "(w4h highlighted in red)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    outp = OUT / "entropy_by_design.png"
    if RUNSET != common.DEFAULT_RUNSET:
        outp = common.out_path(OUT, "entropy_by_design_report", RUNSET, True)
    fig.savefig(outp, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {outp}")

    # Print which design maxes each metric
    print()
    print(f"argmax H(avg |pcorr|):   {agg['H_avg_pcorr_mean'].idxmax()}")
    print(f"argmax H(mean per-block): {agg['H_mean_perblock_mean'].idxmax()}")


def plot_paper(agg):
    """Paper version: the two named entropies in bits, paper design labels, no
    run-label chrome. Left: by design. Right: coupling entropy vs N/P."""
    labels = [common.design_label(d) for d in DESIGNS]
    max_H = np.log2(7)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    ax = axes[0]
    x = np.arange(len(DESIGNS))
    ax.errorbar(x, agg["coupling_entropy_bits_mean"], yerr=agg["coupling_entropy_bits_std"],
                fmt="o-", capsize=4, color="#2c3e50", lw=1.5, label="Coupling entropy")
    ax.errorbar(x + 0.08, agg["dominance_entropy_bits_mean"], yerr=agg["dominance_entropy_bits_std"],
                fmt="s--", capsize=4, color="#7f8c8d", lw=1.2, label="Dominance entropy")
    ax.axhline(max_H, color="#888", linestyle=":", lw=1, label="Maximum, log2 7")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Fleet mean entropy (bits)")
    ax.set_xlabel("Block design")
    ax.set_title("Entropy by block design")
    ax.legend(fontsize=9, loc="lower left")
    ax.grid(True, alpha=0.3)
    ax = axes[1]
    for i, d in enumerate(DESIGNS):
        ax.errorbar(agg["n_over_p"].iloc[i], agg["coupling_entropy_bits_mean"].iloc[i],
                    yerr=agg["coupling_entropy_bits_std"].iloc[i], fmt="o", capsize=4,
                    color="#2c3e50", markersize=7)
        ax.annotate(labels[i], (agg["n_over_p"].iloc[i], agg["coupling_entropy_bits_mean"].iloc[i]),
                    xytext=(6, 4), textcoords="offset points", fontsize=9, color="#333")
    ax.set_xscale("log")
    ax.axhline(max_H, color="#888", linestyle=":", lw=1)
    ax.set_xlabel("Samples per block / variables (log scale)")
    ax.set_ylabel("Fleet mean coupling entropy (bits)")
    ax.set_title("Coupling entropy by samples per variable")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    outp = common.out_path(OUT, "entropy_by_design", RUNSET, PAPER)
    fig.savefig(outp, dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"saved {outp}")


if __name__ == "__main__":
    main()
