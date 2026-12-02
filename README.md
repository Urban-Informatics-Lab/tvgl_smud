# What drives building electricity use?

Code and data for *What drives building electricity use? A multi-scale estimate of the conditional dependence using the time-varying graphical lasso* by Chi On Ho and Rishee K. Jain.

Thirteen buildings in Sacramento, California over 2017. A time-varying graphical lasso estimates how strongly hourly electricity use couples to seven external drivers (outdoor temperature, humidity, wind speed, solar irradiance, and freeway mainline, off-ramp, and on-ramp traffic) across ten block designs that slice and pool the year differently.

## Contents

```
data/      the seven drivers, hourly, per building; shared weather and PeMS traffic
results/   fitted precision matrices and summary tables (13 buildings x 10 block designs)
figures/   output directory for reproduce.py
code/      tvgl/ (solver), drivers/, figures/, common.py, run_experiment.py
```

The eighth variable, metered hourly electricity use, was provided by the Sacramento Municipal Utility District (SMUD) under a non-disclosure agreement and is not included. Buildings use the anonymized aliases from the paper; no parcel number, address, coordinate, or footprint geometry appears here.

## Running

```
pip install -r requirements.txt
python reproduce.py                 # every figure and table in the paper
python reproduce.py fleet_cascade   # one script by name
```

Python 3.11+ (versions pinned in `requirements.txt`). Optional dependencies for rebuilding the driver inputs in `code/drivers/` are listed as comments in `requirements.txt`. All computations are deterministic.

To run the TVGL solver on your own hourly building CSV (`energy_kWh` plus drivers), edit `code/example_config.json` and run:

```
python code/run_experiment.py code/example_config.json
```

`FIGURES.md` maps each figure and table in the paper to the script that generates it.

## Sources and license

Weather: ERA5 via Open-Meteo (Copernicus Climate Change Service). Traffic: Caltrans PeMS. Footprints: (c) OpenStreetMap contributors (ODbL). Building attributes: Sacramento County Assessor, USFS Tree Canopy Cover, JRC Global Surface Water. Full attribution in `NOTICE`.

Code is licensed under MIT (`LICENSE`), data tables under CC BY 4.0 (`LICENSE-DATA`), and one third-party-derived function under BSD (`THIRD-PARTY-NOTICES`).

Method: Hallac, Park, Boyd, and Leskovec, *Network Inference via the Time-Varying Graphical Lasso* (2017). Please cite it for the method and this paper for the application; see `CITATION.cff`.
