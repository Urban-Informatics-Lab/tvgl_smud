#!/usr/bin/env python3
"""Regenerate every figure and table in the paper from results/.

    python reproduce.py                 # all of them
    python reproduce.py fleet_cascade   # one, by the name of its script

The order matters in one place: tables reads two CSVs that
signature_entropy and moderator_model write, so those run first.
"""
from __future__ import annotations

import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIGURES = ROOT / "code" / "figures"

# In dependency order.
SCRIPTS = [
    "signature_entropy",      # the entropy criterion that selects W4h, and its table
    "fleet_cascade",          # mean coupling, every driver at every design
    "dominance_carpet",       # which driver dominates each block, one building
    "multiscale_grids",       # dominant driver and entropy, buildings x designs
    "intraday_panels",        # through the year and across the day, at W4h
    "radar_overlay",          # the coupling profile of each building type
    "moderator_model",        # coupling strength on the static attributes
    "partial_residuals",      # the significant terms of that model
    "tables",                 # the two tables, as markdown
]


def run(name: str) -> bool:
    script = FIGURES / f"{name}.py"
    if not script.exists():
        print(f"no such script: {name}")
        return False
    t0 = time.time()
    print(f"\n=== {name}")
    r = subprocess.run([sys.executable, str(script)], cwd=ROOT,
                       capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stdout[-2000:])
        print(r.stderr[-2000:])
        print(f"--- {name} FAILED")
        return False
    print(f"--- {name} in {time.time() - t0:.0f}s")
    return True


def main() -> None:
    wanted = sys.argv[1:] or SCRIPTS
    before = {p for p in (ROOT / "figures").rglob("*")} if (ROOT / "figures").exists() else set()
    failed = [n for n in wanted if not run(n)]
    after = {p for p in (ROOT / "figures").rglob("*") if p.is_file()}
    print(f"\n{len(after - before)} new files in figures/, {len(after)} in total")
    if failed:
        raise SystemExit(f"failed: {', '.join(failed)}")


if __name__ == "__main__":
    main()
