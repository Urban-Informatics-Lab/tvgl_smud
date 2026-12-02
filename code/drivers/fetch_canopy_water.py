"""Extract tree canopy cover (USFS) and surface water fraction (JRC) via Google Earth Engine.

Set the EE_PROJECT environment variable if your Earth Engine account requires a project ID.
"""
import ee
import pandas as pd
import numpy as np
from scipy.interpolate import CubicSpline
import os
import sys
import time

# ── 1. Helper spatial data fusion components ──────────────────────────────


def fetch_nlcd_canopy(meta_path):
    """Extract Static Tree Canopy % from NLCD."""
    meta = pd.read_csv(meta_path)
    labels = meta["column_label"].tolist()
    lats = meta["latitude"].tolist()
    lons = meta["longitude"].tolist()
    
    try: ee.Initialize(project=os.environ.get("EE_PROJECT"))
    except: return None
    
    building_buffers = [ee.Geometry.Point([lons[i], lats[i]]).buffer(100) for i in range(len(labels))]
    fc_buildings = ee.FeatureCollection([ee.Feature(building_buffers[i], {'label': labels[i]}) for i in range(len(labels))])

    # NLCD 2017 annual Percent Tree Cover (30m scale, released in v2023-5)
    image = ee.Image('USGS/NLCD_RELEASES/2023_REL/TCC/v2023-5/TCC_v2023-5_CONUS_2017')
    canopy = image.select('Science_Percent_Tree_Canopy_Cover')
    
    reduced = canopy.reduceRegions(collection=fc_buildings, reducer=ee.Reducer.mean(), scale=30)
    
    try:
        results = reduced.getInfo()
        records = [{'label': f['properties']['label'], 'canopy_percent': f['properties']['mean']}
                   for f in results['features'] if f['properties'].get('mean') is not None]
        return pd.DataFrame(records).set_index('label')
    except Exception as e:
        print(f"Canopy Fetch Error: {e}")
        return None

def fetch_jrc_water(meta_path):
    """Extract Static Water Bodies % from JRC Global Surface Water."""
    meta = pd.read_csv(meta_path)
    labels = meta["column_label"].tolist()
    lats = meta["latitude"].tolist()
    lons = meta["longitude"].tolist()
    
    try: ee.Initialize(project=os.environ.get("EE_PROJECT"))
    except: return None
    
    # 1000m buffer is used for water to capture macro thermal river proximity (100m is too tight as no buildings sit physically in the river)
    water_buffers = [ee.Geometry.Point([lons[i], lats[i]]).buffer(1000) for i in range(len(labels))]
    fc_buildings = ee.FeatureCollection([ee.Feature(water_buffers[i], {'label': labels[i]}) for i in range(len(labels))])

    # JRC Global Surface Water (max_extent creates a binary mask where 1=water, 0=land)
    image = ee.Image('JRC/GSW1_4/GlobalSurfaceWater')
    water_mask = image.select('max_extent')
    
    reduced = water_mask.reduceRegions(collection=fc_buildings, reducer=ee.Reducer.mean(), scale=30)
    
    try:
        results = reduced.getInfo()
        # Scale to percentage representing fraction of buffer that is water
        records = [{'label': f['properties']['label'], 'water_pct': f['properties']['mean'] * 100}
                   for f in results['features'] if f['properties'].get('mean') is not None]
        return pd.DataFrame(records).set_index('label')
    except Exception as e:
        print(f"Water Fetch Error: {e}")
        return None


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--buildings", required=True,
                   help="CSV with column_label, latitude, and longitude per building")
    p.add_argument("--out", default="surroundings.csv",
                   help="where to write the canopy and water columns")
    a = p.parse_args()
    canopy = fetch_nlcd_canopy(a.buildings)
    water = fetch_jrc_water(a.buildings)
    out = pd.concat([canopy, water], axis=1)
    out.to_csv(a.out)
    print(f"wrote {a.out}: {len(out)} buildings")


if __name__ == "__main__":
    main()
