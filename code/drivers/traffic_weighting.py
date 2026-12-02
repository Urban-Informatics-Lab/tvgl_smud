"""Distance-weighted freeway traffic flows (mainline, off-ramp, on-ramp) per building.

Weights each station flow by exp(-d / alpha), where d is distance in kilometers
(alpha = 0.3 km for mainline, 0.1 km for ramps). Station metadata and hourly flows are
in data/; building coordinates are omitted.

    python traffic_weighting.py --buildings b.csv --stations s.csv --flows f.csv
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

WEATHER_TZ = "Etc/GMT+7"           # POSIX sign convention: Etc/GMT+7 == UTC-7

def process_real_traffic_layer(pems_data, pems_meta, valid_meta, alpha=0.3, st_type='ML'):
    # Filter metadata for this specific station type
    type_meta = pems_meta[pems_meta['Type'] == st_type]
    if type_meta.empty:
        return None
        
    results = {}
    for _, row in valid_meta.iterrows():
        apn = row['column_label']
        lat, lon = row['latitude'], row['longitude']
        
        # Calculate IDW = sum( Flow * exp(-d / alpha) )
        flows = np.zeros(len(pems_data))
        for _, st in type_meta.iterrows():
            st_id = str(st['ID'])
            if st_id in pems_data.columns:
                d = np.sqrt(((lat - st['Latitude'])*111)**2 + ((lon - st['Longitude'])*111*np.cos(np.radians(lat)))**2)
                weight = np.exp(-d / alpha)
                flows += pems_data[st_id].fillna(0).values * weight
        results[apn] = flows
        
    df = pd.DataFrame(results, index=pems_data.index)
    df.index.name = 'datetime'
    return df

ALPHA_MAINLINE_KM = 0.3
ALPHA_RAMP_KM = 0.1


def main():
    import argparse
    p = argparse.ArgumentParser(description="Weight station flows to each building.")
    p.add_argument("--buildings", required=True,
                   help="CSV with column_label, latitude, and longitude per building")
    p.add_argument("--stations", required=True, help="the PeMS station table")
    p.add_argument("--flows", required=True, help="hourly flows, one column per station")
    p.add_argument("--out", default="drivers")
    a = p.parse_args()

    buildings = pd.read_csv(a.buildings)
    stations = pd.read_csv(a.stations)
    flows = pd.read_csv(a.flows, parse_dates=["datetime"], index_col="datetime")
    os.makedirs(a.out, exist_ok=True)
    for kind, alpha in (("ML", ALPHA_MAINLINE_KM), ("FR", ALPHA_RAMP_KM),
                        ("OR", ALPHA_RAMP_KM)):
        s = process_real_traffic_layer(flows, stations, buildings, alpha=alpha,
                                       st_type=kind)
        if s is not None:
            s.to_csv(os.path.join(a.out, f"traffic_{kind.lower()}.csv"))
            print(f"  wrote traffic_{kind.lower()}.csv")


if __name__ == "__main__":
    main()
