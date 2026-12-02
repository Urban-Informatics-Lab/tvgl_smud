# `results/`

Thirteen buildings × ten block designs = 130 cells. In a design name, `D` slices
consecutive days, `W` pools the days of an ISO week, `M` pools a calendar month, and the
number is the window in hours: `D24h`, `D8h`, `D4h`, `W24h`, `W8h`, `W4h`, `M24h`, `M8h`,
`M4h`, `M1h`.

## `theta/<Building>_<Design>.npz`

```python
z = np.load("results/theta/AptB_W4h.npz", allow_pickle=True)
theta = z["theta"]                             # (n_blocks, 8, 8)
variables = [str(v) for v in z["variables"]]   # the row/column order
```

One precision matrix per block, in block order; `variables` labels the 8 rows and columns,
electricity first then the seven drivers. Rounded to three decimals. An off-diagonal zero
means the edge was penalized out of that block.

## `blocks/<Building>_<Design>.csv`

One row per block, same order as `theta`: `period` (`2017W01` weekly, `2017M01` monthly, a
date for a consecutive design), `hour_bucket` (start hour 0–23 for `D` designs; 0-based
window index within the day for `W` and `M` designs, e.g., 0–5 for 4h),
`day_type` (`weekday`, `weekend`, or `all`), `block_size` (hourly samples).

## `partial_correlations.csv.gz`

One row per (building, design, block, driver). `partial_correlation` is
`-theta[e,i] / sqrt(|theta[e,e] * theta[i,i]|)` with `e` the electricity row, signed; the
intraday panels plot the signed value, while the summary figures and moderator regression
use the absolute value.

## `dominance.csv`

One row per cell.

| Column | |
|---|---|
| `n_blocks` | blocks in the cell |
| `most_frequently_dominant`, `share_pct` | the driver with the largest absolute coupling in the most blocks, and its share; blocks in which every coupling is zero are excluded |
| `dominance_entropy_bits` | Shannon entropy of those winner counts |
| `strongest_mean_coupling` | the driver with the largest block-mean coupling |
| `mean_abs_R_<driver>` | block-mean absolute coupling, zeros included |
| `tie` | whether the winner count tied |
| `silent_pct` | share of blocks in which every coupling is zero |
