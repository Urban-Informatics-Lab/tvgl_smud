"""Print the entropy and moderator coefficient tables as markdown to stdout.

Reads intermediate CSVs written by signature_entropy.py and moderator_model.py.
"""
import sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.dirname(__import__("os").path.abspath(__file__))))
import common
from collections import Counter
import numpy as np
import pandas as pd

from common import BUILDINGS  # noqa: F401  (import guard)
from common import load_pcorr_series

BASE = "figures"

TERM_LABEL = {
    "Intercept": "intercept (apartment, weekday)",
    "C(type)[T.Office]": "office", "C(type)[T.Retail]": "retail",
    "C(type)[T.Warehouse]": "warehouse",
    "year_built_z": "year built", "floor_area_sqft_z": "floor area",
    "height_m_z": "height", "tree_canopy_pct_z": "tree canopy",
    "water_pct_z": "water coverage",
    "hour_sin": "hour (sin)", "hour_cos": "hour (cos)",
    "month_sin": "month (sin)", "month_cos": "month (cos)",
    "C(day_type)[T.weekend]": "weekend", "Group Var": "building random effect",
}


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def table_entropy():
    d = pd.read_csv(f"{BASE}/entropy_by_building_design.csv")
    g = (d.groupby("design")["dominance_entropy_bits"]
           .agg(["mean", "min", "max"]).reset_index())
    g["order"] = g["design"].map({d: i for i, d in enumerate(common.DESIGNS)})
    g = g.sort_values("order")
    out = ["| Block design | Mean entropy (bits) | Lowest | Highest |",
           "|---|---|---|---|"]
    for _, r in g.iterrows():
        out.append(f"| {common.design_label(r['design'], True)} | {r['mean']:.3f} "
                   f"| {r['min']:.2f} | {r['max']:.2f} |")
    return "\n".join(out)


def table_moderators():
    d = pd.read_csv(f"{BASE}/moderator_coefficients_full_reml.csv")
    d = d[d["outcome"] == "abs"]
    out = ["| Driver | Term | Coefficient | SE | p |", "|---|---|---|---|---|"]
    for drv in common.DRIVER_NAME:
        sub = d[d["driver"] == drv]
        if sub.empty:
            continue
        first = True
        for _, r in sub.iterrows():
            name = common.DRIVER_NAME[drv] if first else ""
            first = False
            p = "" if pd.isna(r["p"]) else (
                "< 0.001" if r["p"] < 0.001 else f"{r['p']:.3f}")
            s = "" if pd.isna(r["p"]) else stars(r["p"])
            out.append(f"| {name} | {TERM_LABEL.get(r['term'], r['term'])} "
                       f"| {r['coef']:+.4f} | {r['se']:.4f} | {p} |")
    return "\n".join(out)


def table_entropy_margin(deltas=(0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10)):
    """Mean dominance entropy across buildings as a function of margin threshold delta."""
    series = {}
    for d in common.DESIGNS:
        series[d] = []
        for a in BUILDINGS:
            rs = common.find_runs(a, d)
            assert rs, (a, d)
            pc, _, _ = load_pcorr_series(rs[0])
            series[d].append(np.abs(pc))
    cols = [common.design_label(d, True) for d in common.DESIGNS]
    out = [
        "| $\\delta$ | " + " | ".join(cols) + " |",
        "|---" * (len(cols) + 1) + "|",
    ]
    for delta in deltas:
        row = []
        for d in common.DESIGNS:
            hs = []
            for A in series[d]:
                order = np.sort(A, axis=1)
                dec = (A.max(axis=1) > 1e-6) & ((order[:, -1] - order[:, -2]) >= delta)
                if dec.any():
                    cnt = Counter(np.argmax(A[dec], axis=1))
                    p = np.array(list(cnt.values()), float) / dec.sum()
                    hs.append(float(-(p * np.log2(p)).sum()))
            val = float(np.mean(hs))
            row.append(f"**{val:.2f}**" if d == "w4h" else f"{val:.2f}")
        lbl = f"{delta:g}" if delta != 0.1 else "0.10"
        out.append(f"| {lbl} | " + " | ".join(row) + " |")
    return "\n".join(out)


if __name__ == "__main__":
    print("### TABLE_ENTROPY\n")
    print(table_entropy())
    print("\n\n### TABLE_ENTROPY_MARGIN\n")
    print(table_entropy_margin())
    print("\n\n### TABLE_MODERATORS\n")
    print(table_moderators())
