"""
Hyperparameter selection for TVGL via grid search.

Replicates the approach from the Hallac et al. (2017) PaperCode:
sweep over (lambda, beta) pairs, score each with AIC, and select
the best combination.

Usage:
    from tvgl.hyperparams import grid_search, compute_aic

    results = grid_search(
        emp_cov_mats=emp_cov_list,
        obs=10,
        penalty_function="element_wise",
        lambda_range=np.linspace(0.1, 1.0, 5),
        beta_range=np.logspace(0, 1.3, 5),
    )
    best = results[0]  # sorted by AIC ascending
    print(f"Best: lambda={best.lambd}, beta={best.beta}, AIC={best.aic}")
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from .solvers import SerialTVGL

logger = logging.getLogger(__name__)


@dataclass
class GridSearchResult:
    """Result from a single (lambda, beta) evaluation."""

    lambd: float
    beta: float
    aic: float
    bic: float
    ebic: float
    avg_temporal_dev: float
    diag_temporal_dev: float
    density: float
    mean_edge_weight: float
    max_edge_weight: float
    n_edges: int
    thetas: list[NDArray[np.float64]] = field(repr=False)
    iterations: int | str = 0
    converged: bool = False
    converged_by: str | None = None
    elapsed: float = 0.0
    # Energy-driver partial correlations (populated when feature_names provided)
    pcorr: dict[str, float] = field(default_factory=dict)
    energy_unexplvar: float = np.nan
    # Whether the best metric value is at the interior of the grid (not on a boundary).
    # "interior" = best is strictly inside the grid; "boundary_lambda", "boundary_beta",
    # "boundary_both" = best is at a grid edge; None = not yet evaluated.
    gs_interior: str | None = None


def compute_aic(
    thetas: list[NDArray[np.float64]],
    emp_cov_mats: list[NDArray[np.float64]],
) -> float:
    """Compute the AIC-like criterion from the paper.

    For each timestep t:
        score_t = -log det(Theta_t) + tr(Theta_t * S_t) + K_t

    where K_t counts the number of changed (off-diagonal) edges between
    Theta_t and Theta_{t-1}, following Hallac et al. (2017)
    (financeInference.py, SynGraphPN.py) for real data where no ground truth
    exists.

    Args:
        thetas: List of precision matrices (one per time block).
        emp_cov_mats: List of empirical covariance matrices (one per block).

    Returns:
        Total AIC score (lower is better).
    """
    total = 0.0
    n_blocks = len(thetas)

    for t in range(n_blocks):
        theta = thetas[t]
        emp_cov = emp_cov_mats[t]

        # -log det(Theta) + tr(Theta * S)
        sign, logdet = np.linalg.slogdet(theta)
        if sign <= 0:
            # Non-positive-definite; penalize heavily
            logdet_term = 1e10
        else:
            logdet_term = -logdet

        trace_term = np.trace(theta @ emp_cov)

        # K: number of changed off-diagonal edges vs previous timestep
        if t == 0:
            k = 0.0
        else:
            diff = thetas[t] - thetas[t - 1]
            diff_offdiag = diff - np.diag(np.diag(diff))
            # Threshold small values (matching paper's eps=1e-2)
            diff_offdiag[(diff_offdiag < 1e-2) & (diff_offdiag > -1e-2)] = 0
            k = float(np.count_nonzero(diff_offdiag))

        total += logdet_term + trace_term + k

    return total


def per_transition_deviations(
    thetas: list[NDArray[np.float64]],
) -> list[float]:
    """Compute per-transition temporal deviations (off-diagonal Frobenius norms).

    Returns:
        List of T-1 deviation values, one per consecutive pair.
    """
    devs = []
    for i in range(1, len(thetas)):
        diff = thetas[i] - thetas[i - 1]
        diff_offdiag = diff - np.diag(np.diag(diff))
        devs.append(float(np.linalg.norm(diff_offdiag, "fro")))
    return devs


def compute_temporal_deviation(
    thetas: list[NDArray[np.float64]],
) -> float:
    """Compute total temporal deviation (sum of Frobenius norms of differences).

    Returns:
        Total temporal deviation.
    """
    return sum(per_transition_deviations(thetas))


def compute_bic(
    thetas: list[NDArray[np.float64]],
    emp_cov_mats: list[NDArray[np.float64]],
    n_obs: int,
) -> float:
    """Compute BIC (Bayesian Information Criterion) for TVGL.

    BIC = sum_i [ n_obs * (-log det(Theta_i) + tr(Theta_i * S_i)) ] + K * log(N)

    where K = total nonzero off-diagonal entries across all blocks,
    and N = n_obs * n_blocks (total observations).

    BIC penalizes complexity more heavily than AIC, especially for
    larger sample sizes.

    Args:
        thetas: List of precision matrices (one per time block).
        emp_cov_mats: List of empirical covariance matrices (one per block).
        n_obs: Number of observations per block.

    Returns:
        Total BIC score (lower is better).
    """
    n_blocks = len(thetas)
    n_total = n_obs * n_blocks

    neg_loglik = 0.0
    k_total = 0

    for t in range(n_blocks):
        theta = thetas[t]
        emp_cov = emp_cov_mats[t]

        sign, logdet = np.linalg.slogdet(theta)
        if sign <= 0:
            neg_loglik += 1e10
        else:
            neg_loglik += n_obs * (-logdet + np.trace(theta @ emp_cov))

        # Count nonzero off-diagonal entries (upper triangle)
        p = theta.shape[0]
        for i in range(p - 1):
            for j in range(i + 1, p):
                if theta[i, j] != 0:
                    k_total += 1

    return neg_loglik + k_total * np.log(n_total)


def compute_ebic(
    thetas: list[NDArray[np.float64]],
    emp_cov_mats: list[NDArray[np.float64]],
    n_obs: int,
    gamma: float = 0.5,
) -> float:
    """Compute EBIC (Extended BIC) for TVGL.

    EBIC = BIC + 4 * K * gamma * log(p)

    where p = number of variables (dimension of precision matrix).
    The extra term penalizes the combinatorial space of possible graphs,
    making EBIC more conservative (sparser) than BIC.

    Reference: Foygel & Drton (2010), "Extended Bayesian Information
    Criteria for Gaussian Graphical Models."

    Args:
        thetas: List of precision matrices (one per time block).
        emp_cov_mats: List of empirical covariance matrices (one per block).
        n_obs: Number of observations per block.
        gamma: EBIC tuning parameter in [0, 1]. Higher = sparser.
            gamma=0 reduces to BIC. gamma=0.5 recommended.

    Returns:
        Total EBIC score (lower is better).
    """
    bic = compute_bic(thetas, emp_cov_mats, n_obs)

    p = thetas[0].shape[0]
    n_blocks = len(thetas)

    k_total = 0
    for t in range(n_blocks):
        theta = thetas[t]
        for i in range(p - 1):
            for j in range(i + 1, p):
                if theta[i, j] != 0:
                    k_total += 1

    return bic + 4 * k_total * gamma * np.log(p)


def compute_avg_temporal_deviation(
    thetas: list[NDArray[np.float64]],
) -> float:
    """Compute average per-transition temporal deviation (off-diagonal only).

    Unlike compute_temporal_deviation which sums across all transitions,
    this divides by (T-1) to give a per-transition average. This makes
    the metric comparable across chains of different length (e.g., a
    360-block summer chain vs a 36-block winter chain).

    Args:
        thetas: List of precision matrices.

    Returns:
        Average per-transition Frobenius norm of off-diagonal differences.
        Returns 0.0 if fewer than 2 blocks.
    """
    if len(thetas) < 2:
        return 0.0
    total = compute_temporal_deviation(thetas)
    return total / (len(thetas) - 1)


def compute_diagonal_temporal_deviation(
    thetas: list[NDArray[np.float64]],
) -> float:
    """Compute average per-transition deviation of the diagonal (Θ_ii only).

    Tracks how conditional variance (1/Θ_ii) changes across blocks.
    This should be plotted SEPARATELY from the off-diagonal temporal_dev
    to distinguish predictability shifts (diagonal) from topology changes
    (off-diagonal).

    For z-scored building energy data, the diagonal reflects how
    predictable each variable is given the others. Diurnal swings in
    Θ_ii[energy] show when energy becomes more/less predictable.

    Args:
        thetas: List of precision matrices.

    Returns:
        Average per-transition L2-norm of diagonal differences.
        Returns 0.0 if fewer than 2 blocks.
    """
    if len(thetas) < 2:
        return 0.0
    total = 0.0
    for i in range(1, len(thetas)):
        diag_diff = np.diag(thetas[i]) - np.diag(thetas[i - 1])
        total += np.linalg.norm(diag_diff)
    return total / (len(thetas) - 1)


def compute_density(
    thetas: list[NDArray[np.float64]],
) -> float:
    """Compute average network density across all blocks.

    Density = fraction of nonzero off-diagonal entries.

    Args:
        thetas: List of precision matrices.

    Returns:
        Average density in [0, 1].
    """
    densities = []
    for theta in thetas:
        p = theta.shape[0]
        total_edges = p * (p - 1) // 2
        if total_edges == 0:
            densities.append(0.0)
            continue
        nonzero = 0
        for i in range(p - 1):
            for j in range(i + 1, p):
                if theta[i, j] != 0:
                    nonzero += 1
        densities.append(nonzero / total_edges)
    return float(np.mean(densities))


def compute_mean_edge_weight(
    thetas: list[NDArray[np.float64]],
) -> float:
    """Compute average absolute weight of nonzero off-diagonal entries.

    Measures signal strength of detected edges.

    Args:
        thetas: List of precision matrices.

    Returns:
        Mean absolute edge weight (0.0 if no edges).
    """
    weights = []
    for theta in thetas:
        p = theta.shape[0]
        for i in range(p - 1):
            for j in range(i + 1, p):
                if theta[i, j] != 0:
                    weights.append(abs(theta[i, j]))
    return float(np.mean(weights)) if weights else 0.0


def compute_max_edge_weight(
    thetas: list[NDArray[np.float64]],
) -> float:
    """Compute maximum absolute weight of nonzero off-diagonal entries.

    Useful for outlier detection and understanding the range of edge strengths.

    Args:
        thetas: List of precision matrices.

    Returns:
        Max absolute edge weight (0.0 if no edges).
    """
    max_w = 0.0
    for theta in thetas:
        p = theta.shape[0]
        for i in range(p - 1):
            for j in range(i + 1, p):
                if theta[i, j] != 0:
                    max_w = max(max_w, abs(theta[i, j]))
    return max_w


def compute_n_edges(
    thetas: list[NDArray[np.float64]],
) -> int:
    """Compute total number of nonzero off-diagonal edges across all blocks.

    Args:
        thetas: List of precision matrices.

    Returns:
        Total edge count (upper triangle only, summed across blocks).
    """
    total = 0
    for theta in thetas:
        p = theta.shape[0]
        for i in range(p - 1):
            for j in range(i + 1, p):
                if theta[i, j] != 0:
                    total += 1
    return total


def get_energy_edges(
    theta: NDArray[np.float64],
    feature_names: list[str] | None,
    target_drivers: list[str],
) -> dict[str, float]:
    """Extract energy-driver partial correlations from a precision matrix.

    Returns |Theta_ij / sqrt(Theta_ii * Theta_jj)| for each driver.
    """
    if feature_names is None or "energy_kWh" not in feature_names:
        return {d: np.nan for d in target_drivers}
    e_idx = feature_names.index("energy_kWh")
    diag = np.diag(theta)
    out = {}
    for d in target_drivers:
        if d in feature_names:
            d_idx = feature_names.index(d)
            denom = np.sqrt(abs(diag[e_idx] * diag[d_idx]))
            if denom > 0 and theta[e_idx, d_idx] != 0:
                out[d] = float(abs(theta[e_idx, d_idx]) / denom)
            else:
                out[d] = 0.0
        else:
            out[d] = np.nan
    return out


def get_energy_unexplained_variance(
    theta: NDArray[np.float64],
    feature_names: list[str] | None,
) -> float:
    """Extract 1/Theta_ii for energy (conditional unexplained variance)."""
    if feature_names is None or "energy_kWh" not in feature_names:
        return np.nan
    e_idx = feature_names.index("energy_kWh")
    diag_val = theta[e_idx, e_idx]
    if diag_val > 0:
        return float(1.0 / diag_val)
    return np.nan


# The seven drivers, used when a caller names none.
DRIVERS_T12 = [
    "temperature_c", "humidity", "wind_speed", "total_solar_received",
    "traffic_ml", "traffic_fr", "traffic_or",
]


def compute_all_metrics(
    thetas: list[NDArray[np.float64]],
    emp_cov_mats: list[NDArray[np.float64]] | None = None,
    n_obs: int | None = None,
    feature_names: list[str] | None = None,
    drivers: list[str] | None = None,
) -> dict:
    """Compute all standard TVGL metrics from precision matrices.

    Always computes: avg_temporal_dev, diag_temporal_dev, density,
    mean_edge_weight, max_edge_weight, n_edges.

    If emp_cov_mats provided: also aic, bic, ebic.
    If feature_names provided: also pcorr_* and energy_unexplvar.

    Returns:
        Dict with metric name -> value. Missing metrics are None/NaN.
    """
    if drivers is None:
        drivers = DRIVERS_T12

    metrics = {
        "avg_temporal_dev": float(compute_avg_temporal_deviation(thetas)),
        "diag_temporal_dev": float(compute_diagonal_temporal_deviation(thetas)),
        "density": float(compute_density(thetas)),
        "mean_edge_weight": float(compute_mean_edge_weight(thetas)),
        "max_edge_weight": float(compute_max_edge_weight(thetas)),
        "n_edges": compute_n_edges(thetas),
    }

    # Information criteria
    if emp_cov_mats is not None:
        metrics["aic"] = float(compute_aic(thetas, emp_cov_mats))
        if n_obs is not None:
            metrics["bic"] = float(compute_bic(thetas, emp_cov_mats, n_obs))
            metrics["ebic"] = float(compute_ebic(thetas, emp_cov_mats, n_obs))
        else:
            metrics["bic"] = None
            metrics["ebic"] = None
    else:
        metrics["aic"] = None
        metrics["bic"] = None
        metrics["ebic"] = None

    # Energy-driver partial correlations (averaged across all blocks)
    if feature_names is not None:
        edge_series = {d: [] for d in drivers}
        unexplvar_series = []
        for t in thetas:
            edges = get_energy_edges(t, feature_names, drivers)
            for d in drivers:
                edge_series[d].append(edges[d])
            unexplvar_series.append(get_energy_unexplained_variance(t, feature_names))

        for d in drivers:
            vals = [v for v in edge_series[d] if not np.isnan(v)]
            metrics[f"pcorr_{d}"] = round(float(np.mean(vals)), 4) if vals else np.nan

        uv_vals = [v for v in unexplvar_series if not np.isnan(v)]
        metrics["energy_unexplvar"] = round(float(np.mean(uv_vals)), 4) if uv_vals else np.nan
    else:
        for d in drivers:
            metrics[f"pcorr_{d}"] = np.nan
        metrics["energy_unexplvar"] = np.nan

    return metrics


def thetas_to_partial_correlations(
    thetas: list[NDArray[np.float64]],
) -> list[NDArray[np.float64]]:
    """Convert precision matrices to partial correlation matrices.

    For a precision matrix Θ, the partial correlation between X_i and X_j
    (conditioned on all other variables) is:
        ρ_ij = -Θ_ij / sqrt(Θ_ii × Θ_jj)

    The diagonal of the output is 1.0 by definition.


    Reference: Lauritzen (1996), Graphical Models, Oxford University Press.

    Args:
        thetas: List of precision matrices (one per time block).

    Returns:
        List of partial correlation matrices. Each has diagonal = 1.0
        and off-diagonal entries in [-1, 1].
    """
    result = []
    for theta in thetas:
        p = theta.shape[0]
        pcorr = np.zeros_like(theta)
        diag = np.diag(theta)
        for i in range(p):
            pcorr[i, i] = 1.0
            for j in range(i + 1, p):
                denom = np.sqrt(diag[i] * diag[j])
                if denom > 0:
                    val = -theta[i, j] / denom
                else:
                    val = 0.0
                pcorr[i, j] = val
                pcorr[j, i] = val
        result.append(pcorr)
    return result


def _solve_single_combo(args: tuple) -> GridSearchResult | None:
    """Solve a single (lambda, beta) combo. Top-level function for pickling."""
    (lambd, beta, emp_cov_mats, obs, penalty_function,
     max_iter, eps, roundup, feature_names, label, idx, n_total) = args
    t0 = time.time()
    try:
        solver = SerialTVGL(
            emp_cov_mat=list(emp_cov_mats),
            obs=obs,
            lambd=lambd,
            beta=beta,
            penalty_function=penalty_function,
            eps=eps,
            roundup=roundup,
            only_1_0_edges=False,
        )
        solver.run_algorithm(max_iter=max_iter)
        elapsed = time.time() - t0

        drivers = ([f for f in feature_names if f != "energy_kWh"]
                   if feature_names is not None else None)
        metrics = compute_all_metrics(solver.thetas, emp_cov_mats, obs,
                                      feature_names=feature_names, drivers=drivers)
        converged = solver.converged_by is not None
        pcorr_dict = {k: v for k, v in metrics.items() if k.startswith("pcorr_")}

        result = GridSearchResult(
            lambd=lambd, beta=beta,
            aic=metrics["aic"], bic=metrics["bic"], ebic=metrics["ebic"],
            avg_temporal_dev=metrics["avg_temporal_dev"],
            diag_temporal_dev=metrics["diag_temporal_dev"],
            density=metrics["density"],
            mean_edge_weight=metrics["mean_edge_weight"],
            max_edge_weight=metrics["max_edge_weight"],
            n_edges=metrics["n_edges"],
            thetas=solver.thetas,
            iterations=solver.iteration,
            converged=converged,
            converged_by=solver.converged_by,
            elapsed=elapsed,
            pcorr=pcorr_dict,
            energy_unexplvar=metrics.get("energy_unexplvar", np.nan),
        )

        logger.info(
            f"  {label}[{idx+1}/{n_total}] λ={lambd:.4f}, β={beta:.4f} → "
            f"Density={metrics['density']:.3f}, Edges={metrics['n_edges']}, "
            f"UnexplVar={metrics.get('energy_unexplvar', float('nan')):.4f}, "
            f"iters={solver.iteration}, {'converged' if converged else 'MAX_ITER'}, "
            f"time={elapsed:.1f}s"
        )
        return result
    except Exception as e:
        logger.warning(f"  {label}[{idx+1}/{n_total}] λ={lambd:.4f}, β={beta:.4f} FAILED: {e}")
        return None


def _solve_grid_combos(
    combos: list[tuple[float, float]],
    emp_cov_mats: list[NDArray[np.float64]],
    obs: int,
    penalty_function: str,
    max_iter: int,
    eps: float,
    roundup: int,
    feature_names: list[str] | None,
    label: str = "",
    n_workers: int = 1,
) -> list[GridSearchResult]:
    """Solve a list of (lambda, beta) combos and return results.

    When n_workers > 1, uses ProcessPoolExecutor for parallel execution.
    """
    n_total = len(combos)
    args_list = [
        (lambd, beta, emp_cov_mats, obs, penalty_function,
         max_iter, eps, roundup, feature_names, label, idx, n_total)
        for idx, (lambd, beta) in enumerate(combos)
    ]

    if n_workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        logger.info(f"  Running {n_total} combos with {n_workers} workers")
        with ProcessPoolExecutor(max_workers=n_workers) as executor:
            raw_results = list(executor.map(_solve_single_combo, args_list))
    else:
        raw_results = [_solve_single_combo(a) for a in args_list]

    return [r for r in raw_results if r is not None]


def _select_elbow(
    results: list[GridSearchResult],
    metric: str,
    tolerance: float,
    max_density: float,
    lambda_range: NDArray[np.float64],
    beta_range: NDArray[np.float64],
) -> tuple[GridSearchResult, list[GridSearchResult]]:
    """Select the elbow along the best-per-λ frontier.

    Strategy:
    1. Build the best-per-λ frontier: for each λ, pick the β that minimizes
       the metric. This gives a 1D curve of metric vs λ.
    2. Walk the frontier from sparse (high λ) to dense (low λ). The elbow is
       the first point where going denser improves the metric by less than
       the tolerance fraction of the remaining gap to the global minimum.
    3. Apply max_density as a hard ceiling.
    4. Set gs_interior based on whether the raw minimum (not the elbow) is at
       a grid boundary — this determines whether auto-extension is needed.

    Returns:
        (selected_best, results_sorted_by_metric)
    """
    sort_keys = {
        "aic": lambda r: r.aic, "bic": lambda r: r.bic, "ebic": lambda r: r.ebic,
        "temporal_dev": lambda r: r.avg_temporal_dev, "density": lambda r: r.density,
        "energy_unexplvar": lambda r: r.energy_unexplvar,
    }
    key_fn = sort_keys.get(metric, sort_keys["ebic"])

    # Sort results by metric ascending
    results.sort(key=key_fn)

    # Build best-per-λ frontier: for each λ, best β
    from collections import defaultdict
    by_lambda: dict[float, GridSearchResult] = {}
    for r in results:
        lam = round(r.lambd, 8)
        if lam not in by_lambda or key_fn(r) < key_fn(by_lambda[lam]):
            by_lambda[lam] = r
    # Sort frontier by λ descending (sparse → dense)
    frontier = [by_lambda[l] for l in sorted(by_lambda.keys(), reverse=True)]

    # Apply density ceiling: remove frontier points above max_density
    frontier_filtered = [r for r in frontier if r.density <= max_density]
    if not frontier_filtered:
        frontier_filtered = frontier  # fallback: ignore ceiling

    # Global minimum on the frontier (after density filter)
    min_val = min(key_fn(r) for r in frontier_filtered)

    # Walk from sparse to dense, find the elbow:
    # The elbow is the sparsest point whose metric is within tolerance of min_val.
    threshold = min_val * (1 + tolerance) if min_val >= 0 else min_val * (1 - tolerance)
    elbow = None
    for r in frontier_filtered:  # sparse → dense order
        if key_fn(r) <= threshold:
            elbow = r
            break
    if elbow is None:
        elbow = min(frontier_filtered, key=key_fn)

    # Boundary detection: is the RAW MINIMUM at the grid edge?
    # This determines auto-extension (not the elbow position).
    raw_min = min(results, key=key_fn)
    lam_min, lam_max = float(lambda_range.min()), float(lambda_range.max())
    beta_min, beta_max = float(beta_range.min()), float(beta_range.max())
    at_lam = raw_min.lambd <= lam_min or raw_min.lambd >= lam_max
    at_beta = raw_min.beta <= beta_min or raw_min.beta >= beta_max
    if at_lam and at_beta:
        elbow.gs_interior = "boundary_both"
    elif at_lam:
        elbow.gs_interior = "boundary_lambda"
    elif at_beta:
        elbow.gs_interior = "boundary_beta"
    else:
        elbow.gs_interior = "interior"

    return elbow, results


def _select_rank_stability(
    results: list[GridSearchResult],
    tolerance: float,
    max_density: float,
    lambda_range: NDArray[np.float64],
    beta_range: NDArray[np.float64],
    ref_density_range: tuple[float, float] = (0.55, 0.70),
    top_k: int = 5,
    top_k_core: int = 3,
    min_top_k_hit: int = 4,
) -> tuple[GridSearchResult, list[GridSearchResult]]:
    """Select parameters via driver rank stability.

    Strategy:
    1. Build best-per-λ frontier (best β per λ by energy_unexplvar).
    2. Find reference ranking at moderate density (ref_density_range).
    3. Mark combos as "stable" if:
       - top_k_core of the top_k_core drivers match reference (top-3 match)
       - AND at least min_top_k_hit of top_k drivers match (4 of 5)
    4. Among stable combos with density ≤ max_density:
       - Find minimum energy_unexplvar
       - Select sparsest combo within tolerance of that minimum

    This balances parsimony (sparse network) with explanatory power
    (low unexplained variance) while ensuring driver rankings are reliable.

    Returns:
        (selected_best, results_sorted_by_energy_unexplvar)
    """
    # Build best-per-λ frontier
    by_lambda: dict[float, GridSearchResult] = {}
    for r in results:
        lam = round(r.lambd, 8)
        if lam not in by_lambda or r.energy_unexplvar < by_lambda[lam].energy_unexplvar:
            by_lambda[lam] = r
    # Sort frontier by density ascending (sparse → dense)
    frontier = sorted(by_lambda.values(), key=lambda r: r.density)

    # Find reference at moderate density
    ref_candidates = [r for r in frontier
                      if ref_density_range[0] <= r.density <= ref_density_range[1]]
    if not ref_candidates:
        # Widen range
        ref_candidates = [r for r in frontier
                          if ref_density_range[0] - 0.10 <= r.density <= ref_density_range[1] + 0.10]
    if not ref_candidates:
        ref_candidates = frontier  # fallback: use all
    ref = min(ref_candidates, key=lambda r: r.energy_unexplvar)

    # Reference ranking
    ref_ranked = sorted(ref.pcorr.items(), key=lambda x: -x[1])
    ref_ranked_names = [name.replace("pcorr_", "") for name, _ in ref_ranked]
    ref_top_k = set(ref_ranked_names[:top_k])
    ref_top_core = set(ref_ranked_names[:top_k_core])

    logger.info(
        f"  Rank stability reference: λ={ref.lambd:.4f}, density={ref.density:.3f}, "
        f"unexplvar={ref.energy_unexplvar:.4f}"
    )
    logger.info(f"  Reference top-{top_k}: {ref_ranked_names[:top_k]}")

    # Find stable combos within max_density
    stable = []
    for r in frontier:
        if r.density > max_density:
            continue
        ranked = sorted(r.pcorr.items(), key=lambda x: -x[1])
        ranked_names = [name.replace("pcorr_", "") for name, _ in ranked]
        top_k_hit = len(set(ranked_names[:top_k]) & ref_top_k)
        top_core_hit = len(set(ranked_names[:top_k_core]) & ref_top_core)
        if top_core_hit >= top_k_core and top_k_hit >= min_top_k_hit:
            stable.append(r)

    if not stable:
        # Relax: require only top_k_core - 1 core matches
        logger.info(f"  No combos meet strict stability criteria; relaxing to core >= {top_k_core - 1}")
        for r in frontier:
            if r.density > max_density:
                continue
            ranked = sorted(r.pcorr.items(), key=lambda x: -x[1])
            ranked_names = [name.replace("pcorr_", "") for name, _ in ranked]
            top_core_hit = len(set(ranked_names[:top_k_core]) & ref_top_core)
            if top_core_hit >= top_k_core - 1:
                stable.append(r)

    if not stable:
        # Last resort: pick best unexplvar within max_density
        logger.info("  No stable combos found; falling back to min unexplvar within max_density")
        candidates = [r for r in frontier if r.density <= max_density]
        if not candidates:
            candidates = frontier
        selected = min(candidates, key=lambda r: r.energy_unexplvar)
    else:
        # Among stable combos: sparsest within tolerance of best unexplvar
        min_unexplvar = min(r.energy_unexplvar for r in stable)
        threshold = min_unexplvar * (1 + tolerance)
        within_tol = [r for r in stable if r.energy_unexplvar <= threshold]
        selected = min(within_tol, key=lambda r: r.density)  # sparsest

    # Boundary detection (for auto-extension)
    raw_min = min(results, key=lambda r: r.energy_unexplvar)
    lam_min, lam_max = float(lambda_range.min()), float(lambda_range.max())
    beta_min, beta_max = float(beta_range.min()), float(beta_range.max())
    at_lam = raw_min.lambd <= lam_min or raw_min.lambd >= lam_max
    at_beta = raw_min.beta <= beta_min or raw_min.beta >= beta_max
    if at_lam and at_beta:
        selected.gs_interior = "boundary_both"
    elif at_lam:
        selected.gs_interior = "boundary_lambda"
    elif at_beta:
        selected.gs_interior = "boundary_beta"
    else:
        selected.gs_interior = "interior"

    # Sort results by energy_unexplvar for output
    results.sort(key=lambda r: r.energy_unexplvar)

    logger.info(
        f"  Selected: λ={selected.lambd:.4f}, β={selected.beta:.4f}, "
        f"density={selected.density:.3f}, unexplvar={selected.energy_unexplvar:.4f}, "
        f"gs_interior={selected.gs_interior}"
    )

    return selected, results


def grid_search(
    emp_cov_mats: list[NDArray[np.float64]],
    obs: int,
    penalty_function: str = "element_wise",
    lambda_range: NDArray[np.float64] | list[float] | None = None,
    beta_range: NDArray[np.float64] | list[float] | None = None,
    max_iter: int = 10000,
    eps: float = 3e-3,
    roundup: int = 3,
    metric: str = "aic",
    feature_names: list[str] | None = None,
    tolerance: float = 0.10,
    max_density: float = 0.50,
    auto_extend: bool = True,
    max_extensions: int = 3,
    n_workers: int = 1,
) -> list[GridSearchResult]:
    """Run TVGL grid search with elbow selection and optional auto-extension.

    Solves the initial grid, selects the elbow (sparsest combo within tolerance
    of the metric minimum, subject to max_density), and optionally extends the
    grid if the elbow is at a boundary.

    Args:
        emp_cov_mats: Pre-computed empirical covariance matrices (one per block).
        obs: Number of observations per block (needed for BIC/EBIC).
        penalty_function: Penalty function name.
        lambda_range: Array of lambda values to try.
        beta_range: Array of beta values to try.
        max_iter: Maximum ADMM iterations per run.
        eps: Convergence threshold.
        roundup: Decimal places for rounding thetas.
        metric: Scoring metric (ascending). Options: "aic", "bic", "ebic",
            "temporal_dev", "density", "energy_unexplvar".
        feature_names: Column names from preprocessed data. If provided,
            computes pcorr_* and energy_unexplvar for each combo.
        tolerance: Elbow tolerance — select the sparsest combo within
            (1 + tolerance) of the metric minimum. Default 0.10 (10%).
        max_density: Maximum allowable density for the selected combo.
            Default 0.50.
        auto_extend: If True, auto-extend the lambda grid when the elbow
            is at a boundary. Default True.
        max_extensions: Maximum number of auto-extension rounds. Default 3.
        n_workers: Number of parallel workers for grid combos. Default 1
            (sequential). Set to e.g. 6 to use 6 cores.

    Returns:
        List of GridSearchResult sorted ascending by the chosen metric.
        The first element is the elbow-selected best (not necessarily the
        raw metric minimum). Its gs_interior field indicates whether the
        selection is at a grid boundary.
    """
    if lambda_range is None:
        lambda_range = np.linspace(0.1, 1.0, 5)
    if beta_range is None:
        beta_range = np.logspace(0, 1.3, 5)

    lambda_range = np.asarray(lambda_range, dtype=float)
    beta_range = np.asarray(beta_range, dtype=float)

    logger.info(
        f"Grid search: {len(lambda_range)} λ × {len(beta_range)} β "
        f"= {len(lambda_range) * len(beta_range)} combinations"
    )
    logger.info(f"  λ range: {lambda_range}")
    logger.info(f"  β range: {beta_range}")
    logger.info(f"  Metric: {metric}, tolerance: {tolerance:.0%}, max_density: {max_density}")

    # --- Initial grid ---
    combos = [(l, b) for l in lambda_range for b in beta_range]
    results = _solve_grid_combos(
        combos, emp_cov_mats, obs, penalty_function,
        max_iter, eps, roundup, feature_names,
        n_workers=n_workers,
    )

    if not results:
        return results

    if metric == "rank_stability":
        # --- Rank stability selection (no auto-extension) ---
        best, results = _select_rank_stability(
            results, tolerance, max_density, lambda_range, beta_range,
        )
        key_fn = lambda r: r.energy_unexplvar
    else:
        # --- Elbow selection + auto-extension loop ---
        solved_lambdas = set(float(l) for l in lambda_range)
        for ext_round in range(max_extensions + 1):
            best, results = _select_elbow(
                results, metric, tolerance, max_density, lambda_range, beta_range,
            )

            if not auto_extend or ext_round == max_extensions:
                break

            # Auto-extend if the raw metric minimum is at a λ boundary.
            if best.gs_interior == "interior":
                break

            raw_min = min(results, key=lambda r: r.energy_unexplvar if metric == "energy_unexplvar" else r.ebic)
            lam_min = float(lambda_range.min())
            lam_max = float(lambda_range.max())

            new_lambdas = []
            if raw_min.lambd <= lam_min:
                # Raw minimum at dense end — extend λ lower
                for k in range(2):
                    new_val = round(lam_min * (0.5 ** (k + 1)), 6)
                    if new_val > 1e-4 and new_val not in solved_lambdas:
                        new_lambdas.append(new_val)
            elif raw_min.lambd >= lam_max:
                # Raw minimum at sparse end — extend λ higher
                for k in range(2):
                    new_val = round(lam_max * (2.0 ** (k + 1)), 6)
                    if new_val not in solved_lambdas:
                        new_lambdas.append(new_val)
            else:
                # Raw minimum is interior but elbow is at boundary — no extension needed
                break

            if not new_lambdas:
                break

            logger.info(
                f"\n  === Auto-extension round {ext_round + 1}: "
                f"adding λ = {new_lambdas} (elbow was at {best.gs_interior}) ==="
            )

            # Solve only the new combos
            new_combos = [(l, b) for l in new_lambdas for b in beta_range]
            new_results = _solve_grid_combos(
                new_combos, emp_cov_mats, obs, penalty_function,
                max_iter, eps, roundup, feature_names,
                label=f"ext{ext_round + 1} ",
                n_workers=n_workers,
            )
            results.extend(new_results)

            # Update tracking
            solved_lambdas.update(new_lambdas)
            lambda_range = np.array(sorted(solved_lambdas))

        sort_keys = {
            "aic": lambda r: r.aic, "bic": lambda r: r.bic, "ebic": lambda r: r.ebic,
            "temporal_dev": lambda r: r.avg_temporal_dev, "density": lambda r: r.density,
            "energy_unexplvar": lambda r: r.energy_unexplvar,
        }
        key_fn = sort_keys.get(metric, sort_keys["ebic"])
    results.sort(key=key_fn)

    # Move elbow-selected best to position 0
    if best in results:
        results.remove(best)
    results.insert(0, best)

    selector = "Rank-stability" if metric == "rank_stability" else "Elbow"
    logger.info(
        f"\nGrid search complete. {selector}-selected best: "
        f"λ={best.lambd:.4f}, β={best.beta:.4f}, "
        f"Density={best.density:.3f}, Edges={best.n_edges}, "
        f"UnexplVar={best.energy_unexplvar:.4f}, "
        f"GS_interior={best.gs_interior}"
    )

    return results
