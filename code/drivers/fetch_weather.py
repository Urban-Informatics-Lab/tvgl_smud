"""Fetch hourly ERA5 weather for 2017 from the Open-Meteo historical archive.

Writes a CSV with temperature, relative humidity, wind speed, and global, direct normal,
and diffuse solar irradiance at Sacramento.
"""
import os
import sys
import argparse
import json
import numpy as np
import pandas as pd
from datetime import datetime, timedelta


def fetch_weather_open_meteo(output_path, start_date="2017-01-01", end_date="2017-12-31"):
    """
    Fetch hourly weather from Open-Meteo ERA5 (real reanalysis data).
    Completely free, no API key needed.
    """
    import urllib.request
    import json
    
    # Sacramento lat/lon
    lat = 38.5816
    lon = -121.4944
    
    url = (f"https://archive-api.open-meteo.com/v1/archive?latitude={lat}&longitude={lon}"
           f"&start_date={start_date}&end_date={end_date}"
           f"&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,"
           f"shortwave_radiation,direct_normal_irradiance,diffuse_radiation,"
           f"et0_fao_evapotranspiration,soil_temperature_0_to_7cm"
           f"&timezone=America%2FLos_Angeles"
           f"&models=era5")

    print(f"  Fetching Open-Meteo ERA5 (models=era5): {start_date} to {end_date}")
    try:
        req = urllib.request.Request(url)
        with urllib.request.urlopen(req) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        print(f"  Fetch error: {e}")
        return None

    hourly = data['hourly']
    
    df = pd.DataFrame({
        "datetime": pd.to_datetime(hourly['time']).tz_localize(None),
        "temperature_c": hourly['temperature_2m'],
        "humidity": hourly['relative_humidity_2m'],
        "wind_speed_kmh": hourly['wind_speed_10m'],
        "wind_speed_ms": np.round(np.asarray(hourly['wind_speed_10m'], dtype=float) / 3.6, 3),
        "solar_ghi": hourly['shortwave_radiation'],
        "solar_dni": hourly['direct_normal_irradiance'],
        "solar_dhi": hourly['diffuse_radiation'],
        "evapotranspiration": hourly['et0_fao_evapotranspiration'],
        "skin_temperature_c": hourly['soil_temperature_0_to_7cm']
    })
    
    # Handle DST duplicates (fall back)
    df = df.groupby("datetime").first()
    
    # Handle DST gaps (spring forward) and ensure straight 24h index
    full_idx = pd.date_range(start=f"{start_date} 00:00:00", end=f"{end_date} 23:00:00", freq="h")
    df = df.reindex(full_idx)
    df = df.apply(pd.to_numeric, errors='coerce')
    df = df.interpolate(method="linear").ffill().bfill()
    df.index.name = "datetime"
    df = df.reset_index()
    
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"  Saved real Open-Meteo weather data: {output_path} ({len(df)} hours)")
    return df


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", default="data/weather_2017.csv")
    a = p.parse_args()
    fetch_weather_open_meteo(a.out)


if __name__ == "__main__":
    main()
