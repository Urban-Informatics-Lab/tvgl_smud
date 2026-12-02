# Figures and tables

`python reproduce.py` writes all outputs below to `figures/`.

## Main text

| Figure | Script | File |
|---|---|---|
| 1 | `fleet_cascade.py` | `fleet_cascade.png` |
| 2 | `dominance_carpet.py` | `dominance_carpet_OffJ.png` |
| 3 | `multiscale_grids.py` | `dominant_driver_grid.png` |
| 4 | `multiscale_grids.py` | `entropy_heatmap.png` |
| 5 | `intraday_panels.py` | `ribbon_<Building>_w4h.png` |
| 6 | `intraday_panels.py` | `intraday_w4h_<Building>.png` |
| 7 | `radar_overlay.py` | `type_radar_overlay_grid_w4h.png` |
| 8 | `moderator_model.py` | `moderator_coefficients_reml.png` |
| 9 | `partial_residuals.py` | `partial_residual_height_m_total_solar_received_reml.png` |

## Supplement

| Item | Script | File |
|---|---|---|
| S1 | (schematic) | drawn manually |
| S2-S14 | `intraday_panels.py` | `ribbon_<Building>_w4h.png` (all 13 buildings) |
| S15-S27 | `intraday_panels.py` | `intraday_w4h_<Building>.png` (all 13 buildings) |
| Entropy, margin robustness (Table S2), and moderator tables (Table S1) | `tables.py` | stdout (markdown) |

## Intermediate CSVs and auxiliary plots

| File | Script and contents |
|---|---|
| `entropy_by_design.png`, `.csv` | `signature_entropy.py`: mean entropy per block design |
| `entropy_by_building_design.csv` | `signature_entropy.py`: entropy per building and design |
| `fleet_mean_abs_R.csv` | `fleet_cascade.py`: values plotted in Figure 1 |
| `moderator_coefficients_full_reml.csv` | `moderator_model.py`: coefficients, SE, z, p, and confidence intervals |
| `driver_baseline_signs.csv` | `moderator_model.py`: mean signed partial correlation per driver (descriptive; regression fits absolute partial correlation) |
| `ribbon_OffJ_24h.png`, `ribbon_OffJ_m1h.png` | `intraday_panels.py`: OffJ at the two extreme block designs |
