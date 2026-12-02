import os
import sys
import json
import time
from datetime import datetime
import pandas as pd
import numpy as np

# Import the new TVGL implementations
sys.path.insert(0, os.path.dirname(__file__))
from tvgl.solvers import SerialTVGL, ParallelTVGL
from tvgl.data import (
    load_csv_data, compute_empirical_covariance, compute_empirical_covariance_centered,
    slice_data, build_mixed_blocks,
)
from tvgl.penalties import PENALTY_MAP
from tvgl.hyperparams import grid_search, compute_all_metrics, DRIVERS_T12

def _trim(df, max_rows, max_cols):
    """Trim columns and rows, preserving the first (date) column."""
    if max_cols is not None:
        cols_to_keep = [df.columns[0]] + list(df.columns[1:max_cols+1])
        df = df[cols_to_keep]
    if max_rows is not None:
        df = df.head(max_rows)
    return df

def _standardize(df):
    """
    Column-wise z-score standardization on numeric columns.
    Ensures input data is exactly zero mean and unit standard deviation column-wise.
    """
    df = df.copy()
    numeric_cols = df.columns[1:]
    std = df[numeric_cols].std()
    std[std == 0] = 1.0
    df[numeric_cols] = (df[numeric_cols] - df[numeric_cols].mean()) / std
    return df

def preprocess_data(input_path, output_path, config):
    """Read raw data, apply preprocessing steps, and save to the experiment folder."""
    print(f"Loading raw data from: {input_path}")
    
    # Use the robust loader instead of direct pd.read_csv to ensure 
    # header and #comment handling is consistent across the project
    data, feature_names, dates = load_csv_data(input_path, has_header=True, has_date_column=True)
    
    # Reconstruct DataFrame for preprocessing steps
    df = pd.DataFrame(data, columns=feature_names)
    if dates is not None:
        df.insert(0, 'Date', dates)

    # Optional column selection
    columns = config.get("columns")
    if columns:
        keep = ["Date"] + [c for c in columns if c in df.columns]
        df = df[keep]
        print(f"Column selection: {len(keep) - 1} features ({len(df.columns) - 1} after filtering)")

    # Time-based filtering
    time_filters = config.get("time_filters", {})
    if time_filters and 'Date' in df.columns:
        initial_len = len(df)
        df['Date_obj'] = pd.to_datetime(df['Date'])
        
        if "start_date" in time_filters:
            df = df[df['Date_obj'] >= pd.to_datetime(time_filters["start_date"])]
        if "end_date" in time_filters:
            df = df[df['Date_obj'] <= pd.to_datetime(time_filters["end_date"])]
            
        if "start_time" in time_filters:
            start_t = pd.to_datetime(time_filters["start_time"]).time()
            df = df[df['Date_obj'].dt.time >= start_t]
        if "end_time" in time_filters:
            end_t = pd.to_datetime(time_filters["end_time"]).time()
            df = df[df['Date_obj'].dt.time <= end_t]
            
        if time_filters.get("weekdays_only", False):
            # Monday=0, Sunday=6
            df = df[df['Date_obj'].dt.dayofweek < 5]
            
        df = df.drop(columns=['Date_obj'])
        print(f"Time filters applied. Dropped {initial_len - len(df)} rows. {len(df)} rows remaining.")
    
    # Missing value handling
    if config.get("auto_fill", False):
        df = df.ffill().bfill().fillna(0)
    else:
        # If we aren't auto-filling, we drop rows with NaNs. 
        if df.isna().any().any():
            print("Warning: Missing values detected. Dropping rows with NaNs since auto_fill is False.")
            df = df.dropna()
            
    # Trimming
    max_rows = config.get("max_rows")
    max_cols = config.get("max_cols")
    df = _trim(df, max_rows, max_cols)
    
    # Standardization (Zero mean, Unit variance)
    if config.get("standardize", True):
        df = _standardize(df)
        print("Standardized numerical columns (mean=0, std=1).")
        
    df.to_csv(output_path, index=False)
    print(f"Preprocessed data exported to: {output_path}")
    print(f"Data shape: {len(df)} rows × {len(df.columns)-1} features")
    return output_path, len(df), len(df.columns)-1

def main():
    config_file = "experiment_config.json"
    if len(sys.argv) > 1:
        config_file = sys.argv[1]
        
    with open(config_file, 'r') as f:
        config = json.load(f)
        
    # Setup Experiment Output Directory
    run_name = config.get("run_name", "experiment")
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    experiment_id = f"{run_name}_{timestamp}"
    # Optional parent folder for batch experiments.
    # Parent folder convention: {YYYYMMDD_HHMM}_{output_parent}
    # The timestamp is generated at run time, not stored in the spec.
    output_parent = config.get("output_parent", None)
    if output_parent:
        # Use LAUNCH_TS env var if set (shared across a batch), otherwise generate now.
        # This ensures all runs in one launch share a parent, while re-launches
        # always create a new folder. The launcher is responsible for setting
        # LAUNCH_TS once per batch to consolidate all building runs together.
        parent_ts = os.environ.get("LAUNCH_TS") or datetime.now().strftime("%Y%m%d_%H%M")
        parent_dir = f"{parent_ts}_{output_parent}"
        smud_dir = os.path.join("results", "smud")
        output_dir = os.path.join(smud_dir, parent_dir, experiment_id)
    else:
        # Single runs go under results/ directly
        output_dir = os.path.join("results", experiment_id)
    os.makedirs(output_dir, exist_ok=True)
    
    # Save a copy of the spec file to the output directory to guarantee absolute reproducibility
    spec_path = os.path.join(output_dir, "spec.json")
    with open(spec_path, 'w') as f:
        json.dump(config, f, indent=4)
    with open(os.path.join(output_dir, "spec_used.json"), 'w') as f:
        json.dump(config, f, indent=4)

    print("=" * 60)
    print(f"STARTING EXPERIMENT: {experiment_id}")
    print(f"Output Directory: {output_dir}")
    print("=" * 60)

    # TVGL Execution
    tvgl_params = config["tvgl_params"]
    cov_type = tvgl_params.get("cov_type", "centered")

    penalty_fn = tvgl_params.get("penalty_function", "group_lasso")
    if isinstance(penalty_fn, int):
        penalty_fn = PENALTY_MAP.get(penalty_fn, "group_lasso")

    # --- Data preparation: two paths, same outputs ---
    #   Both produce: emp_cov_mats, obs, feature_names, preprocessed_path
    mb_cfg = config.get("mixed_blocks")
    if mb_cfg:
        # Variable-block path (e.g., w4h, m1h): build blocks from per-building data
        apn = mb_cfg["pilot_building"]
        season = mb_cfg["mode"]
        block_mode = mb_cfg.get("block_mode", "h1_week")
        data_folder = mb_cfg["data_folder"]
        file_pattern = mb_cfg.get("file_pattern", "APN_{apn}_drivers.csv")

        year_filter = mb_cfg.get("year", None)
        holiday_handling = mb_cfg.get("holiday_handling", "asweekday")
        print(f"\nBuilding mixed blocks: APN={apn}, season={season}, "
              f"block_mode={block_mode}, cov={cov_type}"
              + (f", year={year_filter}" if year_filter else "")
              + (f", holidays={holiday_handling}" if holiday_handling != "asweekday" else ""))
        drivers = mb_cfg.get("drivers", None)
        emp_cov_mats, block_meta, feature_names, standardized_df = build_mixed_blocks(
            data_folder, file_pattern, apn, season, cov_type, block_mode=block_mode,
            drivers=drivers, year=year_filter, holiday_handling=holiday_handling)
        print(f"Built {len(emp_cov_mats)} blocks")
        print(f"  Block sizes: {block_meta['block_size'].value_counts().to_dict()}")
        print(f"  Day types: {block_meta['day_type'].value_counts().to_dict()}")

        obs = int(round(block_meta["block_size"].mean()))
        preprocessed_path = os.path.join(output_dir, "preprocessed_data.csv")
        standardized_df.to_csv(preprocessed_path, index=False)
        block_meta.to_csv(os.path.join(output_dir, "block_metadata.csv"), index=False)
    else:
        # Standard path: preprocess → load → slice into equal blocks
        data_src = config["data_source"]
        input_path = os.path.expanduser(f"{data_src['folder']}/{data_src['file_name']}")
        preprocessed_path = os.path.join(output_dir, "preprocessed_data.csv")

        try:
            _, rows, cols = preprocess_data(input_path, preprocessed_path, config["preprocessing"])
        except Exception as e:
            print(f"Failed to load or preprocess data: {e}")
            return

        length_of_slice = tvgl_params.get("length_of_slice", 10)
        data, feature_names, dates = load_csv_data(
            preprocessed_path, has_header=True, has_date_column=True,
        )
        if length_of_slice <= 0:
            obs = data.shape[0]
        else:
            obs = length_of_slice
        data_blocks, _ = slice_data(data, obs, dates)
        if cov_type == "centered":
            _cov_fn = compute_empirical_covariance_centered
        else:
            _cov_fn = compute_empirical_covariance
        emp_cov_mats = [_cov_fn(block) for block in data_blocks]

    # Derive driver list from actual features
    _drivers = [f for f in feature_names if f != "energy_kWh"] if feature_names else DRIVERS_T12

    print(f"\nInitializing TVGL Solver... ({len(emp_cov_mats)} blocks, obs={obs})")

    # --- Hyperparameter search (optional) ---
    param_search = config.get("param_search")
    if param_search:
        print("\n" + "=" * 60)
        print("  HYPERPARAMETER GRID SEARCH")
        print("=" * 60)

        lam_cfg = param_search.get("lambda_range", [0.1, 1.0, 5])
        beta_cfg = param_search.get("beta_range", [1, 20, 5])
        if len(lam_cfg) > 3:
            lambda_range = np.array(lam_cfg)
        else:
            lambda_range = np.linspace(lam_cfg[0], lam_cfg[1], int(lam_cfg[2]))
        if len(beta_cfg) > 3:
            beta_range = np.array(beta_cfg)
        else:
            beta_range = np.logspace(
                np.log10(beta_cfg[0]), np.log10(beta_cfg[1]), int(beta_cfg[2])
            )
        metric = param_search.get("metric", "aic")
        tolerance = param_search.get("tolerance", 0.10)
        max_density = param_search.get("max_density", 0.50)
        auto_extend = param_search.get("auto_extend", True)

        n_workers = param_search.get("n_workers", 1)
        gs_results = grid_search(
            emp_cov_mats=emp_cov_mats,
            obs=obs,
            penalty_function=penalty_fn,
            lambda_range=lambda_range,
            beta_range=beta_range,
            max_iter=tvgl_params.get("max_iter", 10000),
            eps=tvgl_params.get("eps", 3e-3),
            roundup=tvgl_params.get("roundup", 3),
            metric=metric,
            feature_names=feature_names,
            tolerance=tolerance,
            max_density=max_density,
            auto_extend=auto_extend,
            n_workers=n_workers,
        )

        if gs_results:
            best = gs_results[0]
            print(f"\nBest parameters: λ={best.lambd:.4f}, β={best.beta:.4f}")
            print(f"  AIC={best.aic:.4f}, BIC={best.bic:.4f}, EBIC={best.ebic:.4f}, "
                  f"AvgTD={best.avg_temporal_dev:.4f}, Density={best.density:.3f}, "
                  f"EnergyUnexplVar={best.energy_unexplvar:.4f}, "
                  f"GS_interior={best.gs_interior}")

            # Save grid search results CSV (all combos, all metrics)
            pcorr_cols = [f"pcorr_{d}" for d in _drivers]
            gs_csv_path = os.path.join(output_dir, "grid_search_results.csv")
            header = ("lambda,beta,aic,bic,ebic,avg_temporal_dev,diag_temporal_dev,"
                      "density,mean_edge_weight,max_edge_weight,n_edges,"
                      "iterations,converged,elapsed,"
                      + ",".join(pcorr_cols) + ",energy_unexplvar,gs_interior")
            with open(gs_csv_path, 'w') as f:
                f.write(header + "\n")
                for r in gs_results:
                    pcorr_vals = ",".join(str(r.pcorr.get(c, "")) for c in pcorr_cols)
                    f.write(f"{r.lambd},{r.beta},{r.aic},{r.bic},{r.ebic},"
                            f"{r.avg_temporal_dev},{r.diag_temporal_dev},"
                            f"{r.density},{r.mean_edge_weight},{r.max_edge_weight},"
                            f"{r.n_edges},{r.iterations},{r.converged},{r.elapsed:.2f},"
                            f"{pcorr_vals},{r.energy_unexplvar},{r.gs_interior or ''}\n")
            print(f"  Saved grid search results: {gs_csv_path}")

            # Save ALL combo thetas to a single .npz
            npz_path = os.path.join(output_dir, "gs_all_thetas.npz")
            npz_data = {}
            for r in gs_results:
                key = f"lam{r.lambd:.6f}_beta{r.beta:.6f}"
                npz_data[key] = np.array(r.thetas)  # shape (n_blocks, p, p)
            np.savez_compressed(npz_path, **npz_data)
            print(f"  Saved all combo thetas: {npz_path} ({len(npz_data)} combos)")

            # Rebuild lambda/beta ranges from actual results (may include auto-extended values)
            actual_lambdas = np.array(sorted(set(r.lambd for r in gs_results)))
            actual_betas = np.array(sorted(set(r.beta for r in gs_results)))

            # Use the best combo's thetas directly (no re-solve)
            thetas = best.thetas
            rho = 1.0
            converged = best.converged
            converged_by = best.converged_by
            iterations = best.iterations
            elapsed = best.elapsed
            lambd = best.lambd
            beta = best.beta
        else:
            print("WARNING: Grid search produced no results. Using config params.")
            gs_results = None

        print("=" * 60 + "\n")

    # --- Single solve (non-gs, or gs fallback) ---
    if not param_search or not gs_results:
        solver_kwargs = dict(
            emp_cov_mat=list(emp_cov_mats),
            obs=obs,
            lambd=tvgl_params.get("lambd", 1.0),
            beta=tvgl_params.get("beta", 1.0),
            penalty_function=penalty_fn,
            eps=tvgl_params.get("eps", 1e-4),
            roundup=tvgl_params.get("roundup", 3),
            only_1_0_edges=False,
        )

        processes = tvgl_params.get("processes", 1)
        if processes > 1:
            solver = ParallelTVGL(processes=processes, **solver_kwargs)
        else:
            solver = SerialTVGL(**solver_kwargs)

        rho = solver.rho
        lambd = solver.lambd
        beta = solver.beta

        print(f"Algorithm parameters: Penalty={solver.penalty_function}, "
              f"λ={lambd}, β={beta}, ρ={rho}")
        print(f"Executing with {processes} process(es)...")

        t0 = time.time()
        max_iter = tvgl_params.get("max_iter", 1000)
        solver.run_algorithm(max_iter=max_iter)
        elapsed = time.time() - t0
        print(f"Solver finished in {solver.iteration} iterations ({elapsed:.1f}s)")

        thetas = solver.thetas
        converged = solver.converged_by is not None
        converged_by = solver.converged_by
        iterations = solver.iteration

    # --- Save thetas as CSVs ---
    for i, theta in enumerate(thetas):
        np.savetxt(os.path.join(output_dir, f"theta_{i}.csv"), theta, delimiter=",")
    print(f"Saved {len(thetas)} precision matrices to {output_dir}/")

    # --- Write rho to spec.json ---
    with open(spec_path, 'r') as f:
        spec_data = json.load(f)
    spec_data["tvgl_params"]["rho"] = rho
    with open(spec_path, 'w') as f:
        json.dump(spec_data, f, indent=4)

    # --- Compute and save run_metrics.json (unified for gs and non-gs) ---
    metrics = compute_all_metrics(thetas, emp_cov_mats, obs, feature_names=feature_names,
                                  drivers=_drivers)
    metrics["converged"] = converged
    metrics["converged_by"] = converged_by
    metrics["iterations"] = iterations
    metrics["elapsed"] = round(elapsed, 2)
    metrics["lambd"] = lambd
    metrics["beta"] = beta
    if param_search and gs_results:
        metrics["gs_interior"] = best.gs_interior
        metrics["gs_tolerance"] = tolerance
        metrics["gs_max_density"] = max_density
    metrics_path = os.path.join(output_dir, "run_metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Saved run metrics to {metrics_path}")
    print(f"  AIC={metrics['aic']:.4f}, BIC={metrics['bic']:.4f}, EBIC={metrics['ebic']:.4f}")
    print(f"  Density={metrics['density']:.3f}, Edges={metrics['n_edges']}, "
          f"{'converged' if converged else 'MAX_ITER'}")

    print("Experiment completed successfully!\n")


if __name__ == "__main__":
    main()
