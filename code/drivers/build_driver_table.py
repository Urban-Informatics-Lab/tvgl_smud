#!/usr/bin/env python3
"""Assemble the per-building driver table on the meter's clock and interval.

    python3 build_driver_table.py [--year 2017] [--out DIR]

Open-Meteo returns the shared weather on a fixed UTC-7 clock: it reports
`utc_offset_seconds` of -25200 for America/Los_Angeles and the series has no daylight
saving transition. The meter reads on Sacramento's civil clock, which does. Irradiance is
also a mean over the hour before its label, while a meter interval labelled H covers H to
H+1. This step applies both corrections and writes one file per building.

It runs after the envelope irradiance, so the solar model keeps the UTC-7 clock its sun
positions are evaluated on. Traffic flows are on the civil clock already and pass through.

The civil clock has no 02:00 on the morning the offset changes, so that hour is
interpolated. Re-labelling consumes the hour after the year's end, so a year's table is
complete only if the weather and the envelope irradiance reach one hour past it.
"""
from __future__ import annotations

import argparse
import os

import pandas as pd

WEATHER_TZ = "Etc/GMT+7"
METER_TZ = "America/Los_Angeles"

# Open-Meteo column -> driver column
WEATHER_COLUMNS = {"temperature_c": "temperature_c", "humidity": "humidity",
                   "wind_speed_ms": "wind_speed"}
TRAFFIC_FILES = ("traffic_ml", "traffic_fr", "traffic_or")
DRIVERS = ("temperature_c", "humidity", "wind_speed", "total_solar_received",
           "traffic_ml", "traffic_fr", "traffic_or")


def on_meter_clock(s: pd.Series, irradiance: bool = False) -> pd.Series:
    """Re-label a UTC-7 series onto the meter's civil clock.

    An irradiance series holds the mean over the hour before its label, so its label runs
    one hour ahead of the meter interval it belongs to.
    """
    idx = pd.DatetimeIndex(s.index).tz_localize(WEATHER_TZ).tz_convert(METER_TZ)
    out = pd.Series(s.to_numpy(), index=idx.tz_localize(None))
    # The civil clock repeats an hour each autumn; the first reading keeps that label.
    out = out[~out.index.duplicated(keep="first")].sort_index()
    return out.shift(-1) if irradiance else out


def build(weather_path: str, solar_path: str, traffic_dir: str, year: int,
          out_dir: str) -> None:
    weather = pd.read_csv(weather_path, parse_dates=["datetime"]).set_index("datetime")
    solar = pd.read_csv(solar_path, parse_dates=[0], index_col=0)
    traffic = {c: pd.read_csv(os.path.join(traffic_dir, f"{c}.csv"),
                              parse_dates=["datetime"]).set_index("datetime")
               for c in TRAFFIC_FILES}

    shared = {out: on_meter_clock(weather[src]) for src, out in WEATHER_COLUMNS.items()}
    hours = pd.date_range(f"{year}-01-01", f"{year}-12-31 23:00", freq="h")
    os.makedirs(out_dir, exist_ok=True)

    empty = 0
    for apn in solar.columns:
        cols = dict(shared)
        cols["total_solar_received"] = on_meter_clock(solar[apn], irradiance=True)
        for c, t in traffic.items():
            if apn in t.columns:
                cols[c] = t[apn]
        df = pd.DataFrame({c: s.reindex(hours) for c, s in cols.items() if c in DRIVERS})
        df = df.reindex(columns=[c for c in DRIVERS if c in df.columns])
        # The hour the civil clock skips each spring falls between two readings.
        df = df.interpolate(limit_area="inside")
        empty = max(empty, int(df.isna().to_numpy().sum()))
        df.index.name = "datetime"
        df.to_csv(os.path.join(out_dir, f"{apn}_drivers.csv"))

    print(f"  wrote {len(solar.columns)} driver tables to {out_dir}")
    if empty:
        print(f"  up to {empty} cells empty at the end of {year}: the meter clock reaches "
              f"one hour past the weather")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--year", type=int, default=2017)
    p.add_argument("--weather")
    p.add_argument("--solar")
    p.add_argument("--traffic-dir", default="drivers")
    p.add_argument("--out")
    a = p.parse_args()
    year = a.year
    weather = a.weather or f"data/weather_{year}.csv"
    solar = a.solar or "drivers/total_solar_received_all.csv"
    build(weather, solar, a.traffic_dir, year, a.out or "drivers/table")


if __name__ == "__main__":
    main()
