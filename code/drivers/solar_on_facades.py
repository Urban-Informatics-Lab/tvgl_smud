"""Solar irradiance received by a building's envelope (walls and roof), net of neighbor shading.

Computes plane-of-array wall irradiance with pvlib (isotropic sky, hourly midpoint sun position),
projects neighboring roofs along the sun vector to obtain wall and roof shadow fractions,
and sums unshaded wall and roof irradiance. Building footprints and coordinates are not
included in this repository.

    python solar_on_facades.py --buildings b.csv --footprints f.geojson --weather w.csv
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

WEATHER_TZ = "Etc/GMT+7"           # POSIX sign convention: Etc/GMT+7 == UTC-7

IRRADIANCE_MIDPOINT_SHIFT = pd.Timedelta(minutes=-30)

def weather_solar_times(weather_index, weather_tz=WEATHER_TZ,
                        midpoint_shift=IRRADIANCE_MIDPOINT_SHIFT):
    """tz-aware times for pvlib solar position, matched row by row to a naive
    weather index whose irradiance values are preceding-hour means."""
    idx = pd.DatetimeIndex(weather_index)
    if idx.tz is not None:
        idx = idx.tz_convert(weather_tz).tz_localize(None)
    return (idx + midpoint_shift).tz_localize(weather_tz)

def compute_facade_solar_real(geocoded_meta, footprints_gdf, weather_df, output_dir,
                               year=2017):
    """Compute hourly facade solar using real weather data (GHI, DNI, DHI)."""
    import pvlib
    from shapely.geometry import Polygon, MultiPolygon

    os.makedirs(output_dir, exist_ok=True)

    lat, lon = 38.5816, -121.4944
    tz = 'America/Los_Angeles'

    if weather_df is None or 'solar_ghi' not in weather_df.columns:
        print("  WARNING: Real weather missing. Bailing from real facade solar method.")
        return None

    yr = str(year)
    weather_2017 = weather_df.loc[f'{yr}-01-01':f'{yr}-12-31 23:59:59'].copy()
    times = weather_solar_times(weather_2017.index)

    real_ghi = weather_2017['solar_ghi'].values
    if 'solar_dni' in weather_df.columns and 'solar_dhi' in weather_df.columns:
        real_dni = weather_2017['solar_dni'].values
        real_dhi = weather_2017['solar_dhi'].values
    else:
        print("  WARNING: DNI/DHI missing, falling back to clear-sky proportions.")
        location = pvlib.location.Location(lat, lon, tz=tz, altitude=10)
        cs = location.get_clearsky(times, model='ineichen')
        ratio = np.divide(real_ghi, cs['ghi'].values, out=np.zeros_like(real_ghi), where=cs['ghi'].values>0)
        real_dni = cs['dni'].values * ratio
        real_dhi = cs['dhi'].values * ratio

    print("  Computing solar positions for real weather...")
    solpos = pvlib.solarposition.get_solarposition(times, lat, lon)

    results = {}
    for _, fp_row in footprints_gdf.iterrows() if footprints_gdf is not None else []:
        apn = fp_row['apn']
        geom = fp_row['geometry']

        if isinstance(geom, MultiPolygon):
            coords = list(geom.geoms[0].exterior.coords)
        elif isinstance(geom, Polygon):
            coords = list(geom.exterior.coords)
        else:
            continue

        facades = []
        for i in range(len(coords) - 1):
            dx = coords[i+1][0] - coords[i][0]
            dy = coords[i+1][1] - coords[i][1]
            azimuth = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
            facade_azimuth = (azimuth + 90) % 360
            # Convert degree deltas to meters (account for cos(lat) on longitude)
            dx_m = dx * 111000 * np.cos(np.radians(coords[i][1]))
            dy_m = dy * 111000
            length = np.sqrt(dx_m**2 + dy_m**2)
            facades.append({'azimuth': facade_azimuth, 'length_m': length})

        if not facades:
            continue

        meta_row = geocoded_meta[geocoded_meta['column_label'] == apn]
        height_m = meta_row.iloc[0].get('height_m', 20) if len(meta_row) > 0 else 20

        total_solar = np.zeros(len(times))
        total_facade_area = 0

        for facade in facades:
            facade_area = facade['length_m'] * height_m
            total_facade_area += facade_area

            try:
                poa = pvlib.irradiance.get_total_irradiance(
                    surface_tilt=90,
                    surface_azimuth=facade['azimuth'],
                    solar_zenith=solpos['apparent_zenith'],
                    solar_azimuth=solpos['azimuth'],
                    dni=real_dni,
                    ghi=real_ghi,
                    dhi=real_dhi,
                )
                irr = poa['poa_global'].fillna(0).values
                total_solar += irr * facade_area
            except Exception:
                pass

        if total_facade_area > 0:
            total_solar /= total_facade_area

        results[apn] = total_solar
        print(f"    {apn} [REAL]: {len(facades)} facades, {total_facade_area:.0f} m2, "
              f"peak solar={np.max(total_solar):.0f} W/m2")

    if results:
        solar_df = pd.DataFrame(results, index=weather_2017.index)
        solar_df.index.name = 'datetime'
        suffix = f"_{yr}" if year != 2017 else ""
        solar_path = os.path.join(output_dir, f'facade_solar_all{suffix}.csv')
        solar_df.to_csv(solar_path)
        print(f"  Saved real facade solar: {solar_path}")
        return solar_df

    return None

def compute_shadow_fractions(geocoded_meta, footprints_gdf, output_dir, year=2017):
    """Polygon-based shadow model using footprint geometry.

    For each target building at each daytime hour:
    1. Project each neighbor's roof polygon onto the ground along the sun vector.
    2. Compute intersection area between shadow polygon and target footprint.
    3. Shadow fraction = total intersection / target footprint area, clipped to [0,1].
    """
    import pvlib
    from shapely.geometry import Polygon, MultiPolygon
    from shapely.ops import unary_union
    from shapely.validation import make_valid

    os.makedirs(output_dir, exist_ok=True)

    lat_ref, lon_ref = 38.5816, -121.4944
    cos_lat = np.cos(np.radians(lat_ref))
    tz = 'America/Los_Angeles'
    yr = str(year)
    times = pd.date_range(f'{yr}-01-01', f'{yr}-12-31 23:00', freq='h', tz=tz)
    solpos = pvlib.solarposition.get_solarposition(times, lat_ref, lon_ref)

    sun_az = solpos['azimuth'].values      # degrees from north
    sun_alt = solpos['apparent_elevation'].values  # degrees above horizon

    # Identify daytime hours (sun above 1°) to skip nighttime
    daytime_mask = sun_alt > 1.0
    daytime_indices = np.where(daytime_mask)[0]

    def geo_to_m(lon, lat):
        """Convert WGS84 to local meters."""
        return (lon - lon_ref) * 111000 * cos_lat, (lat - lat_ref) * 111000

    def polygon_to_m(geom):
        """Convert a shapely polygon from WGS84 to local meters."""
        if isinstance(geom, MultiPolygon):
            geom = max(geom.geoms, key=lambda g: g.area)
        coords = list(geom.exterior.coords)
        m_coords = [geo_to_m(lon, lat) for lon, lat in coords]
        poly = Polygon(m_coords)
        if not poly.is_valid:
            poly = make_valid(poly)
        return poly

    # Pre-convert all footprints to local meter polygons
    building_polys = {}   # apn -> Polygon in meters
    building_heights = {} # apn -> float
    building_centroids = {} # apn -> (x_m, y_m)

    if footprints_gdf is None or len(footprints_gdf) == 0:
        print("  WARNING: No footprints available for shadow computation")
        return None

    for _, fp_row in footprints_gdf.iterrows():
        apn = fp_row['apn']
        geom = fp_row['geometry']
        if geom is None or geom.is_empty:
            continue

        poly_m = polygon_to_m(geom)
        if poly_m.is_empty or poly_m.area < 1:
            continue

        building_polys[apn] = poly_m
        building_centroids[apn] = (poly_m.centroid.x, poly_m.centroid.y)

        # Get height from metadata
        meta_row = geocoded_meta[geocoded_meta['column_label'] == apn]
        h = meta_row.iloc[0].get('height_m', 20) if len(meta_row) > 0 else 20
        if pd.isna(h):
            h = 20
        building_heights[apn] = float(h)

    apn_list = list(building_polys.keys())
    print(f"  Shadow model: {len(apn_list)} buildings with footprints, "
          f"{len(daytime_indices)} daytime hours")

    # Pre-compute neighbor pairs within 300m (generous cutoff for shadow reach)
    neighbors = {}  # apn -> [(neighbor_apn, centroid_dist), ...]
    for apn in apn_list:
        cx, cy = building_centroids[apn]
        nbrs = []
        for other_apn in apn_list:
            if other_apn == apn:
                continue
            ox, oy = building_centroids[other_apn]
            dist = np.sqrt((cx - ox)**2 + (cy - oy)**2)
            if dist < 300:
                nbrs.append((other_apn, dist))
        neighbors[apn] = nbrs

    results = {}
    for target_apn in apn_list:
        target_poly = building_polys[target_apn]
        target_area = target_poly.area

        shadow_fraction = np.zeros(len(times))
        nbrs = neighbors[target_apn]

        if not nbrs:
            results[target_apn] = shadow_fraction
            continue

        # For each daytime hour, compute shadow from all neighbors
        for t_idx in daytime_indices:
            alt = sun_alt[t_idx]
            az = sun_az[t_idx]

            # Shadow displacement direction: opposite of sun azimuth
            shadow_len_per_m = 1.0 / np.tan(np.radians(alt))
            shadow_dx = -np.sin(np.radians(az)) * shadow_len_per_m
            shadow_dy = -np.cos(np.radians(az)) * shadow_len_per_m

            total_shadow_area = 0.0

            for n_apn, centroid_dist in nbrs:
                n_height = building_heights[n_apn]

                # Quick check: can this neighbor's shadow reach the target?
                max_shadow_len = n_height * shadow_len_per_m
                if max_shadow_len < centroid_dist - 50:  # 50m buffer for polygon extent
                    continue

                n_poly = building_polys[n_apn]

                # Project neighbor's roof vertices onto ground plane
                shift_x = shadow_dx * n_height
                shift_y = shadow_dy * n_height

                try:
                    # Shadow polygon = union of ground footprint and projected roof
                    roof_shadow = Polygon([
                        (x + shift_x, y + shift_y)
                        for x, y in n_poly.exterior.coords
                    ])
                    if not roof_shadow.is_valid:
                        roof_shadow = make_valid(roof_shadow)
                    shadow_poly = unary_union([n_poly, roof_shadow]).convex_hull

                    intersection = target_poly.intersection(shadow_poly)
                    total_shadow_area += intersection.area
                except Exception:
                    continue

            if target_area > 0:
                shadow_fraction[t_idx] = min(total_shadow_area / target_area, 1.0)

        results[target_apn] = shadow_fraction
        mean_s = np.mean(shadow_fraction)
        max_s = np.max(shadow_fraction)
        print(f"    {target_apn}: mean shadow={mean_s:.3f}, max={max_s:.3f}")

    if results:
        shadow_df = pd.DataFrame(results, index=times.tz_localize(None))
        shadow_df.index.name = 'datetime'
        suffix = f"_{yr}" if year != 2017 else ""
        shadow_path = os.path.join(output_dir, f'shadow_fraction_all{suffix}.csv')
        shadow_df.to_csv(shadow_path)
        print(f"  Saved shadow fractions: {shadow_path}")
        return shadow_df

    return None

def compute_total_solar_received(geocoded_meta, footprints_gdf, weather_df, output_dir,
                                  year=2017):
    """Compute total solar power received by each building (walls + roof), in Watts.

    For each building at each hour:
      total_solar = Σ_walls [ POA_wall_i × wall_area_i × (1 - wall_shadow_frac_i) ]
                  + GHI × roof_area × (1 - roof_shadow_frac)

    Where:
      - POA_wall_i = pvlib plane-of-array irradiance on wall face i (tilt=90°)
      - wall_shadow_frac_i = fraction of wall i blocked by neighbors (area-based projection)
      - GHI = global horizontal irradiance (from weather data)
      - roof_area = footprint area (horizontal projection)
      - roof_shadow_frac = fraction of roof blocked by neighbors (area-based projection
        onto horizontal plane at building roof height)

    Output is total Watts received (not W/m²). Z-scoring normalizes magnitude
    for TVGL. The temporal pattern — WHEN solar load is high vs low for THIS
    building given its geometry and neighbors — is what matters.

    """
    import pvlib
    from shapely.geometry import Polygon, MultiPolygon

    os.makedirs(output_dir, exist_ok=True)

    lat_ref, lon_ref = 38.5816, -121.4944
    cos_lat = np.cos(np.radians(lat_ref))
    tz = 'America/Los_Angeles'

    if weather_df is None or 'solar_ghi' not in weather_df.columns:
        print("  WARNING: Real weather missing for net facade solar.")
        return None

    yr = str(year)
    weather_yr = weather_df.loc[f'{yr}-01-01':f'{yr}-12-31 23:59:59']
    times = weather_solar_times(weather_yr.index)

    solpos = pvlib.solarposition.get_solarposition(times, lat_ref, lon_ref)
    sun_az = solpos['azimuth'].values
    sun_alt = solpos['apparent_elevation'].values

    daytime_mask = sun_alt > 1.0
    daytime_indices = np.where(daytime_mask)[0]

    def geo_to_m(lon, lat):
        return (lon - lon_ref) * 111000 * cos_lat, (lat - lat_ref) * 111000

    # ------------------------------------------------------------------
    # Pre-compute building geometry in local meters
    # ------------------------------------------------------------------
    building_walls = {}    # apn -> list of wall dicts with start_m, end_m, azimuth, etc.
    building_boxes = {}    # apn -> (x_min, x_max, y_min, y_max, height)
    building_polys_m = {}  # apn -> Shapely Polygon in local meters
    building_heights = {}  # apn -> float

    if footprints_gdf is None or len(footprints_gdf) == 0:
        print("  WARNING: No footprints for net facade solar.")
        return None

    for _, fp_row in footprints_gdf.iterrows():
        apn = fp_row['apn']
        geom = fp_row['geometry']
        if geom is None or geom.is_empty:
            continue

        if isinstance(geom, MultiPolygon):
            coords = list(max(geom.geoms, key=lambda g: g.area).exterior.coords)
        elif isinstance(geom, Polygon):
            coords = list(geom.exterior.coords)
        else:
            continue

        meta_row = geocoded_meta[geocoded_meta['column_label'] == apn]
        height_m = float(meta_row.iloc[0].get('height_m', 20)) if len(meta_row) > 0 else 20.0
        if pd.isna(height_m):
            height_m = 20.0
        building_heights[apn] = height_m

        # Convert to meters and extract walls
        m_coords = [geo_to_m(lon, lat) for lon, lat in coords]
        walls = []
        xs, ys = zip(*m_coords)
        from shapely.geometry import Polygon as ShapelyPoly_
        building_poly_m = ShapelyPoly_(m_coords)

        for i in range(len(m_coords) - 1):
            x0, y0 = m_coords[i]
            x1, y1 = m_coords[i + 1]
            dx, dy = x1 - x0, y1 - y0
            length = np.sqrt(dx**2 + dy**2)
            if length < 0.5:  # skip degenerate edges
                continue
            # Facade azimuth: wall runs along bearing, facade faces perpendicular
            wall_bearing = (np.degrees(np.arctan2(dx, dy)) + 360) % 360
            facade_azimuth = (wall_bearing + 90) % 360
            midx, midy = (x0 + x1) / 2, (y0 + y1) / 2
            walls.append({
                'start_m': (x0, y0),
                'end_m': (x1, y1),
                'midpoint_m': (midx, midy),
                'azimuth': facade_azimuth,
                'length_m': length,
                'area_m2': length * height_m,
            })

        if walls:
            building_walls[apn] = walls
            building_boxes[apn] = (min(xs), max(xs), min(ys), max(ys), height_m)
            building_polys_m[apn] = building_poly_m

    apn_list = list(building_walls.keys())
    print(f"  Net facade solar: {len(apn_list)} buildings with walls, "
          f"{len(daytime_indices)} daytime hours, year={year}")

    # ------------------------------------------------------------------
    # Pre-compute neighbor pairs within 300m
    # ------------------------------------------------------------------
    neighbors = {}
    for apn in apn_list:
        walls = building_walls[apn]
        cx = np.mean([w['midpoint_m'][0] for w in walls])
        cy = np.mean([w['midpoint_m'][1] for w in walls])
        nbrs = []
        for other in apn_list:
            if other == apn:
                continue
            bx = building_boxes[other]
            ocx = (bx[0] + bx[1]) / 2
            ocy = (bx[2] + bx[3]) / 2
            dist = np.sqrt((cx - ocx)**2 + (cy - ocy)**2)
            if dist < 300:
                nbrs.append(other)
        neighbors[apn] = nbrs

    # ------------------------------------------------------------------
    # Wall-level obstruction: project neighbor silhouette onto wall plane
    # ------------------------------------------------------------------
    from shapely.geometry import Polygon as ShapelyPolygon, box as shapely_box
    from shapely.validation import make_valid

    def compute_wall_shadow_fraction(wall_start_m, wall_end_m, wall_height,
                                     facade_azimuth,
                                     sun_az_rad, sun_alt_rad,
                                     nbr_poly_m, nbr_height):
        """Compute the fraction of a wall face shadowed by a neighbor building.

        Projects the neighbor's roof silhouette along the sun vector onto the
        target wall's plane.  Returns the fraction of wall area blocked (0–1).

        The wall is a vertical rectangle from ground to wall_height, spanning
        from wall_start_m to wall_end_m horizontally.

        Approach:
          1. Define the wall plane in a local 2D coordinate system:
             u-axis = along wall (0 to wall_length), v-axis = up (0 to wall_height).
          2. For each neighbor roof vertex, trace a ray from that vertex in the
             direction of the sun (toward the wall).  Find where it hits the wall
             plane, convert to (u, v) coordinates.
          3. The shadow on the wall = convex hull of these projected points,
             clipped to the wall rectangle [0, length] × [0, height].
          4. Fraction = intersection area / wall area.
        """
        wx0, wy0 = wall_start_m
        wx1, wy1 = wall_end_m
        wall_dx = wx1 - wx0
        wall_dy = wy1 - wy0
        wall_len = np.sqrt(wall_dx**2 + wall_dy**2)
        if wall_len < 0.5 or wall_height < 0.5:
            return 0.0

        # Wall direction unit vector (along the wall)
        wu = wall_dx / wall_len
        wv = wall_dy / wall_len
        # Outward normal from facade_azimuth (compass bearing of the outward-facing direction)
        nx = np.sin(np.radians(facade_azimuth))
        ny = np.cos(np.radians(facade_azimuth))

        # Sun direction vector (from sun toward ground — shadow direction)
        sdx = -np.sin(sun_az_rad)
        sdy = -np.cos(sun_az_rad)
        sdz = -np.tan(sun_alt_rad)  # negative = downward

        # Check: does the sun illuminate this wall face?
        # Sun must be on the normal side of the wall (dot product > 0)
        sun_dot_normal = np.sin(sun_az_rad) * nx + np.cos(sun_az_rad) * ny
        if sun_dot_normal <= 0:
            # Sun is behind this wall — no direct irradiance anyway
            return 0.0

        # For each roof vertex of the neighbor, project along sun direction
        # onto the wall plane.
        # Wall plane passes through (wx0, wy0) with normal (nx, ny, 0) [vertical plane].
        # A point P on the plane satisfies: (P - wall_origin) · normal = 0
        # Ray: R(t) = roof_vertex + t * sun_direction
        # Solve: (roof_vertex + t*sun_dir - wall_origin) · (nx, ny, 0) = 0
        # t = -((roof_vertex - wall_origin) · normal) / (sun_dir · normal)
        # Then project hit point onto wall (u, v) coords.

        denom = sdx * nx + sdy * ny  # sun_dir · wall_normal (horizontal only)
        if abs(denom) < 1e-10:
            return 0.0  # sun parallel to wall plane

        # Get neighbor polygon vertices at roof level
        if isinstance(nbr_poly_m, ShapelyPolygon):
            roof_coords = list(nbr_poly_m.exterior.coords)
        else:
            return 0.0

        projected_uv = []
        for rx, ry in roof_coords:
            # Project from roof (rx, ry, nbr_height) along sun direction to wall plane
            numerator = (rx - wx0) * nx + (ry - wy0) * ny
            t = -numerator / denom
            if t < 0:
                continue  # shadow falls away from wall, not toward it

            # Hit point in 3D
            hx = rx + t * sdx
            hy = ry + t * sdy
            hz = nbr_height + t * sdz  # vertical position on wall

            # Convert to wall (u, v) coordinates
            u = (hx - wx0) * wu + (hy - wy0) * wv  # along wall
            v = hz  # vertical

            projected_uv.append((u, v))

        # Also project ground-level corners (rx, ry, 0)
        for rx, ry in roof_coords:
            numerator = (rx - wx0) * nx + (ry - wy0) * ny
            t = -numerator / denom
            if t < 0:
                continue
            hx = rx + t * sdx
            hy = ry + t * sdy
            hz = 0 + t * sdz
            u = (hx - wx0) * wu + (hy - wy0) * wv
            v = hz
            projected_uv.append((u, v))

        if len(projected_uv) < 3:
            return 0.0

        # Build shadow polygon on wall, clip to wall rectangle
        try:
            shadow_poly = ShapelyPolygon(projected_uv).convex_hull
            if not shadow_poly.is_valid:
                shadow_poly = make_valid(shadow_poly)
            wall_rect = shapely_box(0, 0, wall_len, wall_height)
            intersection = shadow_poly.intersection(wall_rect)
            wall_area = wall_len * wall_height
            return min(intersection.area / wall_area, 1.0) if wall_area > 0 else 0.0
        except Exception:
            return 0.0

    # ------------------------------------------------------------------
    # Roof shadow: project neighbor roofs onto target's horizontal roof
    # plane (z = target_height).  Same area-based approach as wall shadow.
    # ------------------------------------------------------------------
    def compute_roof_shadow_fraction(target_poly_m, target_height,
                                     sun_az_rad, sun_alt_rad,
                                     nbr_poly_m, nbr_height):
        """Fraction of target's roof shadowed by a neighbor's full silhouette.

        Projects the neighbor's complete 3D silhouette (ground footprint +
        roof shifted by sun vector) onto the horizontal plane at z = target_height.
        The shadow polygon is the convex hull of the ground footprint union the
        shifted roof — capturing both the neighbor's walls and roof.

        Only neighbors taller than the target can cast roof shadow.
        Returns intersection area / target roof area.
        """
        if nbr_height <= target_height:
            return 0.0  # shorter neighbor can't shadow roof from above

        if sun_alt_rad < 0.01:
            return 0.0

        try:
            nbr_coords = list(nbr_poly_m.exterior.coords)

            # For each neighbor vertex at BOTH z=0 and z=nbr_height,
            # trace a ray from that vertex along the sun direction and find
            # where it hits z = target_height.
            # Ray from (vx, vy, vz) in sun direction: (vx + t*sdx, vy + t*sdy, vz + t*sdz)
            # where sdx = -sin(az), sdy = -cos(az), sdz = -tan(alt) [downward from sun]
            # Solve vz + t*sdz = target_height => t = (target_height - vz) / sdz
            sdx = -np.sin(sun_az_rad)
            sdy = -np.cos(sun_az_rad)
            sdz = -np.tan(sun_alt_rad)

            if abs(sdz) < 1e-10:
                return 0.0

            projected = []
            for vz in [0.0, nbr_height]:
                t = (target_height - vz) / sdz
                if t < 0:
                    continue  # shadow goes away from target roof
                for vx, vy in nbr_coords:
                    px = vx + t * sdx
                    py = vy + t * sdy
                    projected.append((px, py))

            if len(projected) < 3:
                return 0.0

            shadow_poly = ShapelyPolygon(projected).convex_hull
            if not shadow_poly.is_valid:
                shadow_poly = make_valid(shadow_poly)
            intersection = target_poly_m.intersection(shadow_poly)
            target_area = target_poly_m.area
            return min(intersection.area / target_area, 1.0) if target_area > 0 else 0.0
        except Exception:
            return 0.0

    # ------------------------------------------------------------------
    # Load weather GHI for roof contribution
    # ------------------------------------------------------------------
    yr = str(year)
    weather_yr = weather_df.loc[f'{yr}-01-01':f'{yr}-12-31 23:59:59']
    ghi = weather_yr['solar_ghi'].values
    real_dni = weather_yr.get('solar_dni', pd.Series(np.zeros(len(weather_yr)))).values
    real_dhi = weather_yr.get('solar_dhi', pd.Series(np.zeros(len(weather_yr)))).values

    # ------------------------------------------------------------------
    # Main: per-building total solar received (walls + roof, in Watts)
    # ------------------------------------------------------------------
    results = {}
    for target_apn in apn_list:
        walls = building_walls[target_apn]
        target_height = building_heights[target_apn]
        target_poly_m = building_polys_m[target_apn]
        roof_area = target_poly_m.area  # horizontal footprint area in m²
        nbrs = neighbors[target_apn]

        nbr_polys = []
        for n_apn in nbrs:
            if n_apn in building_polys_m:
                nbr_polys.append((n_apn, building_polys_m[n_apn]))

        # --- Wall contribution ---
        wall_solar = np.zeros(len(times))  # total Watts from all walls

        for wall in walls:
            wall_start = wall['start_m']
            wall_end = wall['end_m']
            wall_area = wall['area_m2']
            facade_az = wall['azimuth']

            # Unobstructed POA for this wall (pvlib)
            try:
                poa = pvlib.irradiance.get_total_irradiance(
                    surface_tilt=90,
                    surface_azimuth=facade_az,
                    solar_zenith=solpos['apparent_zenith'],
                    solar_azimuth=solpos['azimuth'],
                    dni=real_dni, ghi=ghi, dhi=real_dhi,
                )
                poa_global = np.nan_to_num(np.asarray(poa['poa_global'], dtype=float))
            except Exception:
                poa_global = np.zeros(len(times))

            # Per-hour wall shadow fraction (area-based)
            wall_shadow = np.zeros(len(times))
            for t_idx in daytime_indices:
                if poa_global[t_idx] <= 0:
                    continue
                az_rad = np.radians(sun_az[t_idx])
                alt_rad = np.radians(sun_alt[t_idx])
                frac_sum = 0.0
                for n_apn, n_poly in nbr_polys:
                    n_height = building_heights.get(n_apn, 20.0)
                    frac_sum += compute_wall_shadow_fraction(
                        wall_start, wall_end, target_height,
                        facade_az, az_rad, alt_rad, n_poly, n_height)
                wall_shadow[t_idx] = min(frac_sum, 1.0)

            # Wall contribution: POA × area × (1 - shadow) in Watts
            wall_solar += poa_global * wall_area * (1.0 - wall_shadow)

        # --- Roof contribution ---
        roof_solar = np.zeros(len(times))
        roof_shadow = np.zeros(len(times))

        for t_idx in daytime_indices:
            if ghi[t_idx] <= 0:
                continue
            az_rad = np.radians(sun_az[t_idx])
            alt_rad = np.radians(sun_alt[t_idx])
            frac_sum = 0.0
            for n_apn, n_poly in nbr_polys:
                n_height = building_heights.get(n_apn, 20.0)
                frac_sum += compute_roof_shadow_fraction(
                    target_poly_m, target_height,
                    az_rad, alt_rad, n_poly, n_height)
            roof_shadow[t_idx] = min(frac_sum, 1.0)

        roof_solar = ghi * roof_area * (1.0 - roof_shadow)

        # --- Total ---
        total_solar = wall_solar + roof_solar
        results[target_apn] = total_solar

        mean_total = np.mean(total_solar[total_solar > 0]) if np.any(total_solar > 0) else 0
        mean_roof_sh = np.mean(roof_shadow[roof_shadow > 0]) if np.any(roof_shadow > 0) else 0
        print(f"    {target_apn}: {len(walls)} walls, roof={roof_area:.0f}m², "
              f"mean total={mean_total/1000:.1f} kW, roof_shadow={mean_roof_sh:.3f}")

    if results:
        total_df = pd.DataFrame(results, index=weather_yr.index)
        total_df.index.name = 'datetime'
        suffix = f"_{yr}" if year != 2017 else ""
        total_path = os.path.join(output_dir, f'total_solar_received_all{suffix}.csv')
        total_df.to_csv(total_path)
        print(f"  Saved total solar received: {total_path}")
        return total_df

    return None


def main():
    import argparse
    p = argparse.ArgumentParser(description="Solar received on a building envelope.")
    p.add_argument("--buildings", required=True,
                   help="CSV with one row per building: column_label, height_m")
    p.add_argument("--footprints", required=True,
                   help="GeoJSON of footprint polygons (property 'apn' matching column_label, including neighbors within 300 m)")
    p.add_argument("--weather", required=True,
                   help="hourly CSV with solar_ghi, solar_dni, solar_dhi")
    p.add_argument("--out", default="drivers", help="directory for the output series")
    a = p.parse_args()

    import geopandas as gpd
    buildings = pd.read_csv(a.buildings)
    footprints = gpd.read_file(a.footprints)
    weather = pd.read_csv(a.weather, parse_dates=["datetime"]).set_index("datetime")
    os.makedirs(a.out, exist_ok=True)

    compute_facade_solar_real(buildings, footprints, weather, a.out)
    compute_shadow_fractions(buildings, footprints, a.out)
    compute_total_solar_received(buildings, footprints, weather, a.out)


if __name__ == "__main__":
    main()
