"""Extract hourly Caltrans PeMS freeway station flows from local District 3 archive files.

Reads Caltrans PeMS d03_text_meta_*.txt and d03_text_station_hour_<year>*.txt.gz archives
and writes local station metadata and wide hourly volume CSVs (mainline, off-ramp, on-ramp).

    python fetch_traffic.py --pems-dir path/to/pems_archives --out pems --year 2017
"""
import os
import glob
import gc
import pandas as pd
import numpy as np

def load_sacramento_stations(pems_dir, out_dir):
    """Load metadata to identify ML, FR, OR stations near Sacramento downtown."""
    meta_files = glob.glob(os.path.join(pems_dir, "d03_text_meta_*.txt"))
    if not meta_files:
        print("  WARNING: No PeMS meta files found.")
        return [], [], []

    # Parse metadata (tab separated)
    meta = pd.read_csv(meta_files[-1], sep='\t')
    
    # Sacramento approx bounding box (using same PAD as Earth Engine script)
    # Lats ~ 38.5, Lons ~ -121.5
    lat_min, lat_max = 38.45, 38.65
    lon_min, lon_max = -121.60, -121.40
    
    mask = (meta['Latitude'] >= lat_min) & (meta['Latitude'] <= lat_max) & \
           (meta['Longitude'] >= lon_min) & (meta['Longitude'] <= lon_max)
    
    local_meta = meta[mask]
    
    ml_stations = local_meta[local_meta['Type'] == 'ML']['ID'].tolist()
    fr_stations = local_meta[local_meta['Type'] == 'FR']['ID'].tolist()
    or_stations = local_meta[local_meta['Type'] == 'OR']['ID'].tolist()
    
    print(f"  Located local stations: {len(ml_stations)} ML, {len(fr_stations)} FR, {len(or_stations)} OR")
    
    # Save station geospatial index for Inverse Distance Weighting computation later
    os.makedirs(out_dir, exist_ok=True)
    local_meta.to_csv(os.path.join(out_dir, "pems_local_metadata.csv"), index=False)
    
    return ml_stations, fr_stations, or_stations

def extract_traffic_archives(ml_stations, fr_stations, or_stations, pems_dir, out_dir, year=2017):
    """Sequence through massive local data archives and extract total flow."""
    archive_files = sorted(glob.glob(os.path.join(pems_dir, f"d03_text_station_hour_{year}*.txt.gz")))
    if not archive_files:
        print("  WARNING: No PeMS hourly archive files found. Skipping.")
        return

    # PeMS Hourly Data Format: Timestamp, Station, District, Route, Dir, Type, Len, Samples, %Obs, Total Flow, Occupancy, Speed
    usecols = [0, 1, 9]  # Timestamp, Station, Total Flow
    names = ['Timestamp', 'Station', 'Flow']
    
    ml_data, fr_data, or_data = [], [], []
    
    # Using python set for O(1) lookup
    ml_set, fr_set, or_set = set(ml_stations), set(fr_stations), set(or_stations)
    all_targets = ml_set | fr_set | or_set

    for file in archive_files:
        print(f"  Processing archive: {os.path.basename(file)} ...")
        # Generator for memory efficiency over multi-gigabyte files
        chunk_iter = pd.read_csv(file, header=None, usecols=usecols, names=names, chunksize=1000000)
        
        for chunk in chunk_iter:
            # Drop empty flows
            chunk = chunk.dropna(subset=['Flow'])
            
            # Filter strictly for our local sacramento stations to shed memory
            local_chunk = chunk[chunk['Station'].isin(all_targets)]
            
            # Separate by mobility vector
            ml_data.append(local_chunk[local_chunk['Station'].isin(ml_set)])
            fr_data.append(local_chunk[local_chunk['Station'].isin(fr_set)])
            or_data.append(local_chunk[local_chunk['Station'].isin(or_set)])
            
        gc.collect()
        
    def pivot_and_save(data_list, filename):
        if not data_list:
            return
        df = pd.concat(data_list)
        df['Timestamp'] = pd.to_datetime(df['Timestamp'])
        # Pivot completely: Rows=Time, Cols=Station ID, Vals=Flow
        df_wide = df.pivot_table(index='Timestamp', columns='Station', values='Flow', aggfunc='sum')
        
        # Ensure strict hourly frequency across the whole year resolving NaNs
        full_idx = pd.date_range(f'{year}-01-01', f'{year}-12-31 23:00:00', freq='h')
        df_wide = df_wide.reindex(full_idx).ffill().fillna(0)

        outpath = os.path.join(out_dir, filename)
        df_wide.to_csv(outpath, index_label='datetime')
        print(f"    Exported {filename}: {df_wide.shape[0]}h x {df_wide.shape[1]} sensors")

    os.makedirs(out_dir, exist_ok=True)
    yr = str(year)
    pivot_and_save(ml_data, f"pems_ml_{yr}.csv")
    pivot_and_save(fr_data, f"pems_fr_{yr}.csv")
    pivot_and_save(or_data, f"pems_or_{yr}.csv")

def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--pems-dir", required=True,
                   help="directory with Caltrans PeMS District 3 archives (d03_text_meta_*.txt, d03_text_station_hour_*.txt.gz)")
    p.add_argument("--out", default="pems", help="output directory")
    p.add_argument("--year", type=int, default=2017)
    a = p.parse_args()
    ml, fr, or_stations = load_sacramento_stations(a.pems_dir, a.out)
    if ml or fr or or_stations:
        extract_traffic_archives(ml, fr, or_stations, a.pems_dir, a.out, year=a.year)


if __name__ == "__main__":
    main()
