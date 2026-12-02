"""Study constants, display labels, and loaders for `results/`."""
from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Thirteen buildings grouped by type (2 apartments, 5 offices, 5 retail, 1 warehouse).
BUILDINGS = [
    "AptB", "AptC",
    "OffA", "OffJ", "OffL", "OffN", "OffO",
    "RetX", "RetY", "RetB", "RetC", "RetD",
    "WhsF",
]

FIGURE_ORDER = BUILDINGS

# Ten block designs: D = consecutive days, W = ISO week pooled, M = calendar month pooled.
DESIGNS = ["24h", "8h", "4h", "w24h", "w8h", "w4h", "m24h", "m8h", "m4h", "m1h"]
DESIGN_LABEL = {
    "24h": "D24h", "8h": "D8h", "4h": "D4h",
    "w24h": "W24h", "w8h": "W8h", "w4h": "W4h",
    "m24h": "M24h", "m8h": "M8h", "m4h": "M4h", "m1h": "M1h",
}
SIGNATURE_DESIGN = "w4h"

BLOCK_DESIGNS = {
    "24h": {"length": 24, "mode": "consecutive"},
    "8h": {"length": 8, "mode": "consecutive"},
    "4h": {"length": 4, "mode": "consecutive"},
    "w24h": {"mode": "h24_week"},
    "w8h": {"mode": "h8_week"},
    "w4h": {"mode": "h4_week"},
    "m24h": {"mode": "h24_month"},
    "m8h": {"mode": "h8_month"},
    "m4h": {"mode": "h4_month"},
    "m1h": {"mode": "h1_month"},
}
assert list(BLOCK_DESIGNS) == DESIGNS

DRIVERS = [
    "temperature_c", "humidity", "wind_speed", "total_solar_received",
    "traffic_ml", "traffic_fr", "traffic_or",
]

DRIVER_NAME = {
    "temperature_c": "Temperature",
    "humidity": "Humidity",
    "wind_speed": "Wind speed",
    "total_solar_received": "Solar irradiance",
    "traffic_ml": "Mainline traffic",
    "traffic_fr": "Off-ramp traffic",
    "traffic_or": "On-ramp traffic",
}
DRIVER_NAME_WRAP = {
    k: v.replace(" traffic", "\ntraffic")
        .replace(" irradiance", "\nirradiance")
        .replace(" speed", "\nspeed")
    for k, v in DRIVER_NAME.items()
}
DRIVER_LABEL = DRIVER_NAME

DRIVER_SHORT = {
    "temperature_c": "temp", "humidity": "humid", "wind_speed": "wind",
    "total_solar_received": "solar", "traffic_ml": "t_ml",
    "traffic_fr": "t_fr", "traffic_or": "t_or",
}

DRIVER_COLORS = {
    "energy_kWh": "#000000",
    "temperature_c": "#d62728",
    "humidity": "#1f77b4",
    "wind_speed": "#aec7e8",
    "total_solar_received": "#ff7f0e",
    "traffic_ml": "#9467bd",
    "traffic_fr": "#c5b0d5",
    "traffic_or": "#e377c2",
}

TYPE_COLORS = {
    "Apartment": "#D94A4A",
    "Office": "#4A90D9",
    "Retail": "#4AD94A",
    "Warehouse": "#D9B14A",
}

NO_SIGNAL_COLOR = "#e8e8e8"


def design_label(design: str, paper: bool = True) -> str:
    return DESIGN_LABEL.get(design, design) if paper else design


def parse_args(argv=None):
    return None, True


def out_path(default_dir=None, stem: str = "", runset=None, paper: bool = True,
             ext: str = ".png") -> Path:
    FIGURES.mkdir(parents=True, exist_ok=True)
    return FIGURES / f"{stem}{ext}"


def theta_file(building: str, design: str) -> Path:
    return RESULTS / "theta" / f"{building}_{design_label(design)}.npz"


def find_runs(building: str, design: str, *_) -> list[str]:
    p = theta_file(building, design)
    return [str(p)] if p.exists() else []


def load_thetas(path: str | Path) -> tuple[np.ndarray, list[str]]:
    z = np.load(path, allow_pickle=True)
    return z["theta"], [str(v) for v in z["variables"]]


def load_pcorr_series(path: str | Path) -> tuple[np.ndarray, list[str], pd.DataFrame | None]:
    """Per-block signed partial correlation of each driver with electricity use.

    Returns (pcorr of shape (n_blocks, 7), driver names, block metadata or None).
    """
    path = Path(path)
    theta, variables = load_thetas(path)
    drivers = [v for v in variables if v != "energy_kWh"]
    e = variables.index("energy_kWh")

    pcorr = np.zeros((len(theta), len(drivers)))
    for t, m in enumerate(theta):
        for j, d in enumerate(drivers):
            i = variables.index(d)
            den = np.sqrt(abs(m[e, e] * m[i, i]))
            pcorr[t, j] = -m[e, i] / den if den > 1e-12 else 0.0

    blocks = RESULTS / "blocks" / f"{path.stem}.csv"
    bm = pd.read_csv(blocks) if blocks.exists() else None
    if bm is not None and set(bm["day_type"]) == {"all"}:
        bm = None
    return pcorr, drivers, bm


def mean_abs_R(path: str | Path) -> dict[str, float]:
    """Block-mean |partial correlation| per driver, silent blocks counted as zero."""
    pcorr, drivers, _ = load_pcorr_series(path)
    return dict(zip(drivers, np.abs(pcorr).mean(axis=0)))


SILENT_EPS = 1e-6


def dominance_summary(pcorr: np.ndarray, drivers: list[str]) -> dict:
    """Per-block dominance and block-mean coupling summaries for one (building, design)."""
    A = np.abs(pcorr)
    sig = A.max(axis=1) > SILENT_EPS
    mean_abs = A.mean(axis=0)
    out = {
        "silent_pct": 100 * (~sig).mean(),
        "n_blocks": len(A),
        "n_nonsilent": int(sig.sum()),
        "mean_abs": dict(zip(drivers, mean_abs)),
        "strongest": drivers[int(np.argmax(mean_abs))],
    }
    q = mean_abs / mean_abs.sum() if mean_abs.sum() > 0 else mean_abs
    qq = q[q > 0]
    out["coupling_entropy"] = float(-(qq * np.log2(qq)).sum())
    if not sig.any():
        out.update(
            dominant=None, share=np.nan, tie=False, counts={},
            dominance_entropy=np.nan, winner_mean_abs=np.nan,
        )
        return out
    idx = np.argmax(A[sig], axis=1)
    counts = Counter(drivers[i] for i in idx)
    top = max(counts.values())
    tied = [d for d, c in counts.items() if c == top]
    dom = max(tied, key=lambda d: mean_abs[drivers.index(d)])
    p = np.array(list(counts.values()), float) / sig.sum()
    out.update(
        dominant=dom,
        share=100 * top / sig.sum(),
        tie=len(tied) > 1,
        tied=tied,
        counts=dict(counts),
        dominance_entropy=float(-(p * np.log2(p)).sum()),
        winner_mean_abs=float(A[sig][idx == drivers.index(dom), drivers.index(dom)].mean()),
    )
    return out
