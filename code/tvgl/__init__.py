"""Time-Varying Graphical Lasso (TVGL) solver package.

Implements ADMM solvers, temporal penalties, block-covariance builders, and metrics
following Hallac et al., "Network Inference via the Time-Varying Graphical Lasso" (2017).
"""
from .hyperparams import (
    DRIVERS_T12,
    compute_aic,
    compute_all_metrics,
    compute_bic,
    compute_ebic,
    get_energy_edges,
    get_energy_unexplained_variance,
    grid_search,
    thetas_to_partial_correlations,
)
from .penalties import PENALTY_MAP
from .solvers import (
    BaseGraphicalLasso,
    ParallelTVGL,
    SerialTVGL,
    SingleGL,
    StaticGL,
)

__all__ = [
    "grid_search",
    "compute_aic",
    "compute_all_metrics",
    "compute_bic",
    "compute_ebic",
    "thetas_to_partial_correlations",
    "PENALTY_MAP",
    "BaseGraphicalLasso",
    "SerialTVGL",
    "ParallelTVGL",
    "StaticGL",
    "SingleGL",
]
