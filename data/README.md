# `data/`

Hourly, 2017.

| | | Script |
|---|---|---|
| `drivers/<Building>.csv.gz` | the seven drivers for one building, as the solver received them | `solar_on_facades.py`, `traffic_weighting.py`, `build_driver_table.py` |
| `weather_2017.csv` | ERA5 at one Sacramento point, on a fixed UTC-7 clock: temperature (°C), humidity (% RH), wind speed (km/h and m/s), global, direct normal and diffuse irradiance (W/m²) | `fetch_weather.py` |
| `pems_stations.csv` | Caltrans PeMS, all 300 detector stations in the metropolitan area, as Caltrans publishes them | `fetch_traffic.py` |
| `pems_hourly_volume_2017.csv.gz` | hourly vehicle counts, one column per station | `fetch_traffic.py` |
| `buildings.csv` | the thirteen buildings | `fetch_canopy_water.py` for the last two columns |

Scripts are in `code/drivers/`. To rebuild the per-building inputs from scratch, supply a
building table CSV (`column_label`, `latitude`, `longitude`, `height_m`) and an
OpenStreetMap footprint GeoJSON (property `apn` matching `column_label`, including
neighboring buildings within 300 m for shading). `fetch_traffic.py` parses locally
downloaded Caltrans PeMS District 3 archives (the extracted station and volume tables are
already in `data/`).

`drivers/` columns: `datetime`, `temperature_c`, `humidity`, `wind_speed` (m/s),
`total_solar_received`, `traffic_ml`, `traffic_fr`, `traffic_or`. The first three are the
shared weather; the last four are computed at the building's own location. The weekly
designs pool by ISO week, so 1 January falls in the previous year's last ISO week and is
in no block: the fits use 8,736 of the 8,760 hours.

Timestamps are Sacramento's civil clock, with daylight saving. `build_driver_table.py`
moves the weather onto it, and moves irradiance one hour further because Open-Meteo
reports it as a mean over the hour before its label. Re-running that step reproduces
these files except the last hour of the year for weather (and the last two for irradiance,
both nighttime zeros), which require readings past the year's end.

`buildings.csv` columns: `building`, `type`, `floor_area_sqft`, `height_m`, `stories`,
`year_built` from the county assessor; `annual_mwh_2017` the metered total;
`tree_canopy_pct` from the USFS Tree Canopy Cover layer and `water_pct` from the JRC
Global Surface Water dataset, both within the building's surroundings.
