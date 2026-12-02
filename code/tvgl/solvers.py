"""
ADMM-based solvers for Graphical Lasso problems.

Implements BaseGraphicalLasso and its subclasses:
- SerialTVGL: Single-process time-varying graphical lasso
- ParallelTVGL: Multi-process time-varying graphical lasso
- StaticGL: Static (independent per block) graphical lasso
- SingleGL: Single-block graphical lasso

Reference: Hallac et al., "Network Inference via the Time-Varying Graphical
Lasso" (2017), https://arxiv.org/abs/1703.01958
"""

from __future__ import annotations

import logging
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import Pipe, Process
from typing import Any

import numpy as np
from numpy.typing import NDArray

from . import penalties as pf
from .data import compute_empirical_covariance, compute_empirical_covariance_centered, load_csv_data, read_network, slice_data

logger = logging.getLogger(__name__)


class BaseGraphicalLasso:
    """Base class for Graphical Lasso solvers using ADMM.

    Manages ADMM state variables (thetas, z-variables, u-variables),
    empirical covariance computation, convergence checking, and
    result evaluation.
    """

    def __init__(
        self,
        filename: str = "",
        length_of_slice: int = 10,
        lambd: float = 1.0,
        beta: float = 0.0,
        processes: int = 1,
        penalty_function: str = "group_lasso",
        datecolumn: bool = True,
        eps: float = 1e-5,
        eps_rel: float = 1e-4,
        roundup: int = 1,
        only_1_0_edges: bool = False,
        emp_cov_mat: list[NDArray[np.float64]] | None = None,
        obs: int | None = None,
        cov_type: str = "centered",
    ):
        self.datecolumn = datecolumn
        self.processes = processes
        self.penalty_function = penalty_function
        self.cov_type = cov_type
        self.dimension: int | None = None
        self.real_thetas: list[NDArray[np.float64]] = []
        self.blockdates: list[str] = []
        self.feature_names: list[str] | None = None

        if emp_cov_mat is not None:
            # Use pre-computed empirical covariance matrices directly
            self.blocks = len(emp_cov_mat)
            self.emp_cov_mat = list(emp_cov_mat)
            self.dimension = emp_cov_mat[0].shape[0]
            self.obs = obs if obs is not None else 10  # default fallback
            self.datasamples = self.obs * self.blocks
            self.real_thetas = [np.array(0.0)] * self.blocks
            self.blockdates = [""] * self.blocks
        else:
            # Load from file
            self.length_of_slice = length_of_slice
            self.emp_cov_mat = []
            self.real_thetas = []
            self.blockdates = []
            self._read_data(filename)

        self.rho = self._get_rho()
        self.max_step = 0.1
        self.lambd = lambd
        self.beta = beta

        n = self.dimension
        assert n is not None

        self.thetas: list[NDArray[np.float64]] = [
            np.zeros((n, n)) for _ in range(self.blocks)
        ]
        self.z0s: list[NDArray[np.float64]] = [
            np.zeros((n, n)) for _ in range(self.blocks)
        ]
        self.z1s: list[NDArray[np.float64]] = [
            np.zeros((n, n)) for _ in range(self.blocks)
        ]
        self.z2s: list[NDArray[np.float64]] = [
            np.zeros((n, n)) for _ in range(self.blocks)
        ]
        self.u0s: list[NDArray[np.float64]] = [
            np.zeros((n, n)) for _ in range(self.blocks)
        ]
        self.u1s: list[NDArray[np.float64]] = [
            np.zeros((n, n)) for _ in range(self.blocks)
        ]
        self.u2s: list[NDArray[np.float64]] = [
            np.zeros((n, n)) for _ in range(self.blocks)
        ]

        # Per-block degree for ADMM theta update.
        # degree=3 for interior blocks, degree=2 for first/last (boundary).
        # eta = degree * rho in the Prox_logdet.
        self.degrees: list[int] = [
            2 if (i == 0 or i == self.blocks - 1) else 3
            for i in range(self.blocks)
        ]
        if self.blocks == 1:
            self.degrees = [1]  # SingleGL-like: only z0
        self.e = eps
        self.eps_rel = eps_rel
        self.roundup = int(roundup)
        self.only_1_0_edges = only_1_0_edges

        self.iteration: int | str = 0
        self.run_time: str = ""

        # Metrics
        self.deviations: NDArray[np.float64] = np.zeros(0)
        self.norm_deviations: NDArray[np.float64] = np.zeros(0)
        self.dev_ratio: float = 0.0

    def _read_data(self, filename: str) -> None:
        """Read data and compute empirical covariance matrices."""
        data, feature_names, dates = load_csv_data(
            filename,
            has_header=True,
            has_date_column=self.datecolumn,
        )
        self.feature_names = feature_names
        self.dimension = data.shape[1]
        self.datasamples = data.shape[0]
        
        if self.length_of_slice is None or self.length_of_slice <= 0:
            self.obs = self.datasamples
        else:
            self.obs = self.length_of_slice
            
        self.blocks = self.datasamples // self.obs

        self.emp_cov_mat = [np.array(0.0)] * self.blocks
        self.real_thetas = [np.array(0.0)] * self.blocks
        self.blockdates = [""] * self.blocks if self.datecolumn else []

        data_blocks, block_date_ranges = slice_data(data, self.obs, dates)

        cov_fn = (compute_empirical_covariance_centered
                  if self.cov_type == "centered"
                  else compute_empirical_covariance)
        for i, block in enumerate(data_blocks):
            if i >= self.blocks:
                break
            self.emp_cov_mat[i] = cov_fn(block)

        if block_date_ranges and self.datecolumn:
            for i, dr in enumerate(block_date_ranges):
                if i >= self.blocks:
                    break
                self.blockdates[i] = dr

    def _get_rho(self) -> float:
        """ADMM augmented Lagrangian penalty parameter."""
        return 1.0

    def run_algorithm(self, max_iter: int = 10000) -> None:
        """Run the ADMM algorithm until convergence or max iterations.

        Checks two convergence criteria each iteration:
          1. **Iterate change** (ours): avg per-block ||Θ^{k+1} - Θ^k||_F < eps
          2. **Primal/dual residuals** (Boyd et al. 2011, same as Hallac's TGraphVX):
             ||r|| <= e_pri  AND  ||s|| <= e_dual
             where r = primal residual (Θ - z disagreement),
                   s = ρ*(z^{k+1} - z^k) (dual residual),
                   and thresholds scale with sqrt(dim) and variable magnitudes.

        Stops when EITHER criterion is met. Logs which triggered first.

        Args:
            max_iter: Maximum number of iterations.
        """
        self._init_algorithm()
        self.iteration = 0
        self.converged_by = None  # will be "iterate", "boyd", or None
        thetas_pre: list[NDArray[np.float64]] = []
        z0s_old: list[NDArray[np.float64]] = []
        z1s_old: list[NDArray[np.float64]] = []
        z2s_old: list[NDArray[np.float64]] = []
        start_time = time.time()

        eps_abs = self.e        # absolute tolerance (Boyd primal/dual)
        eps_rel = self.eps_rel  # relative tolerance

        while self.iteration < max_iter:
            if self.iteration % 500 == 0 or self.iteration == 1:
                logger.info(
                    f"\n*** Iteration {self.iteration} ***\n"
                    f"Time passed: {time.time() - start_time:.3g}s\n"
                    f"Rho: {self.rho}  Degrees: {self.degrees[0]}/{self.degrees[-1]}"
                )

            self._theta_update()
            self._z_update()
            self._u_update()

            if self.iteration > 0 and thetas_pre:
                # --- Criterion 1: per-block average iterate change ---
                iterate_change = sum(
                    np.linalg.norm(self.thetas[i] - thetas_pre[i])
                    for i in range(self.blocks)
                ) / self.blocks
                iterate_converged = iterate_change < eps_abs

                # --- Criterion 2: Boyd primal/dual residuals ---
                # Primal residual: how much Θ and z disagree
                #   r = [Θ_i - z0_i, Θ_{i-1} - z1_{i-1}, Θ_i - z2_i] for all i
                res_pri_sq = 0.0
                ax_norm_sq = 0.0
                z_norm_sq = 0.0
                for i in range(self.blocks):
                    r0 = self.thetas[i] - self.z0s[i]
                    res_pri_sq += np.sum(r0 ** 2)
                    ax_norm_sq += np.sum(self.thetas[i] ** 2)
                    z_norm_sq += np.sum(self.z0s[i] ** 2)
                for i in range(self.blocks - 1):
                    r1 = self.thetas[i] - self.z1s[i]
                    r2 = self.thetas[i + 1] - self.z2s[i + 1]
                    res_pri_sq += np.sum(r1 ** 2) + np.sum(r2 ** 2)
                    ax_norm_sq += np.sum(self.thetas[i] ** 2) + np.sum(self.thetas[i + 1] ** 2)
                    z_norm_sq += np.sum(self.z1s[i] ** 2) + np.sum(self.z2s[i + 1] ** 2)
                res_pri = np.sqrt(res_pri_sq)

                # Dual residual: how much z changed (scaled by rho)
                res_dual_sq = 0.0
                rho_atu_sq = 0.0
                for i in range(self.blocks):
                    dz0 = self.z0s[i] - z0s_old[i]
                    res_dual_sq += np.sum(dz0 ** 2)
                    rho_atu_sq += np.sum(self.u0s[i] ** 2)
                for i in range(self.blocks - 1):
                    dz1 = self.z1s[i] - z1s_old[i]
                    dz2 = self.z2s[i + 1] - z2s_old[i + 1]
                    res_dual_sq += np.sum(dz1 ** 2) + np.sum(dz2 ** 2)
                    rho_atu_sq += np.sum(self.u1s[i] ** 2) + np.sum(self.u2s[i + 1] ** 2)
                res_dual = self.rho * np.sqrt(res_dual_sq)

                # Thresholds (Boyd eq. 3.12-3.13)
                n_vars = sum(t.size for t in self.thetas)  # total scalar variables
                n_constraints = n_vars + 2 * (self.blocks - 1) * self.thetas[0].size
                e_pri = np.sqrt(n_constraints) * eps_abs + eps_rel * max(np.sqrt(ax_norm_sq), np.sqrt(z_norm_sq))
                e_dual = np.sqrt(n_vars) * eps_abs + eps_rel * self.rho * np.sqrt(rho_atu_sq)

                boyd_converged = (res_pri <= e_pri) and (res_dual <= e_dual)

                if iterate_converged or boyd_converged:
                    if iterate_converged and boyd_converged:
                        self.converged_by = "both"
                    elif iterate_converged:
                        self.converged_by = "iterate"
                    else:
                        self.converged_by = "boyd"
                    logger.info(
                        f"\n  Converged by: {self.converged_by} at iteration {self.iteration + 1}\n"
                        f"  Iterate change (avg): {iterate_change:.6f} (eps={eps_abs})\n"
                        f"  Boyd primal: {res_pri:.4f} <= {e_pri:.4f} {'✓' if res_pri <= e_pri else '✗'}\n"
                        f"  Boyd dual:   {res_dual:.4f} <= {e_dual:.4f} {'✓' if res_dual <= e_dual else '✗'}"
                    )
                    break

            thetas_pre = [t.copy() for t in self.thetas]
            z0s_old = [z.copy() for z in self.z0s]
            z1s_old = [z.copy() for z in self.z1s]
            z2s_old = [z.copy() for z in self.z2s]
            self.iteration += 1

        self.run_time = f"{time.time() - start_time:.3g}"
        self._final_tuning(self.converged_by is not None, max_iter)

    def _theta_update(self) -> None:
        pass

    def _z_update(self) -> None:
        pass

    def _u_update(self) -> None:
        pass

    def _init_algorithm(self) -> None:
        pass

    def _terminate_processes(self) -> None:
        pass

    def _final_tuning(self, stopping_criteria: bool, max_iter: int) -> None:
        """Round thetas and optionally binarize edges."""
        self.thetas = [np.round(theta, self.roundup) for theta in self.thetas]
        if self.only_1_0_edges:
            self._binarize_edges()
        self._terminate_processes()
        if stopping_criteria:
            logger.info(f"\nConverged after {self.iteration} iterations")
        else:
            logger.info(f"\nMax iterations ({max_iter}) reached")

    def _binarize_edges(self) -> None:
        """Convert edge weights to binary (0 or 1)."""
        for k in range(self.blocks):
            n = self.dimension
            assert n is not None
            for i in range(n - 1):
                for j in range(i + 1, n):
                    val = 1.0 if self.thetas[k][i, j] != 0 else 0.0
                    self.thetas[k][i, j] = val
                    self.thetas[k][j, i] = val

    def temporal_deviations(self) -> None:
        """Compute temporal deviations between neighboring thetas."""
        self.deviations = np.zeros(self.blocks - 1)
        for i in range(self.blocks - 1):
            dif = self.thetas[i + 1] - self.thetas[i]
            np.fill_diagonal(dif, 0)
            self.deviations[i] = np.linalg.norm(dif)
        try:
            max_dev = np.max(self.deviations)
            if max_dev > 0:
                self.norm_deviations = self.deviations / max_dev
                self.dev_ratio = float(max_dev) / float(np.mean(self.deviations))
            else:
                self.norm_deviations = self.deviations
                self.dev_ratio = 0.0
        except (ZeroDivisionError, ValueError):
            self.norm_deviations = self.deviations
            self.dev_ratio = 0.0

    def correct_edges(self) -> None:
        """Compute edge accuracy metrics against real thetas."""
        self.real_edges = 0
        self.real_edgeless = 0
        self.correct_positives = 0
        self.all_positives = 0
        n = self.dimension
        assert n is not None

        for real_network, network in zip(self.real_thetas, self.thetas):
            for i in range(n - 1):
                for j in range(i + 1, n):
                    if real_network[i, j] != 0:
                        self.real_edges += 1
                        if network[i, j] != 0:
                            self.correct_positives += 1
                            self.all_positives += 1
                    else:
                        self.real_edgeless += 1
                        if network[i, j] != 0:
                            self.all_positives += 1

        if self.all_positives > 0:
            self.precision = self.correct_positives / self.all_positives
        else:
            self.precision = 0.0

        if self.real_edges > 0:
            self.recall = self.correct_positives / self.real_edges
        else:
            self.recall = 0.0

        if self.precision + self.recall > 0:
            self.f1score = (
                2 * self.precision * self.recall / (self.precision + self.recall)
            )
        else:
            self.f1score = 0.0


def _theta_update_block(
    z0: NDArray[np.float64],
    z1: NDArray[np.float64],
    z2: NDArray[np.float64],
    u0: NDArray[np.float64],
    u1: NDArray[np.float64],
    u2: NDArray[np.float64],
    emp_cov: NDArray[np.float64],
    degree: int,
    rho: float,
    dimension: int,
) -> NDArray[np.float64]:
    """Compute the theta update (Prox_logdet) for a single block.

    Solves: minimize -log det(X) + tr(S*X) + (eta/2)||X - A||^2_F
    where A = average of consensus variables, S = empirical covariance,
    and eta = degree * rho (matching Hallac's ADMM_x).

    degree = 2 for boundary blocks (first/last), 3 for interior blocks.

    Solution via eigendecomposition of M = eta*A - S:
        X = (1/(2*eta)) * Q * diag(d + sqrt(d^2 + 4*eta)) * Q^T
    """
    eta = degree * rho
    a = (z0 + z1 + z2 - u0 - u1 - u2) / float(degree)
    a_sym = (a + a.T) / 2.0
    m = eta * a_sym - emp_cov
    d, q = np.linalg.eigh(m)
    sqrt_matrix = np.sqrt(d**2 + 4.0 * eta * np.ones(dimension))
    diagonal = np.diag(d) + np.diag(sqrt_matrix)
    return np.real((1.0 / (2.0 * eta)) * q @ diagonal @ q.T)


class SerialTVGL(BaseGraphicalLasso):
    """Serial (single-process) Time-Varying Graphical Lasso solver."""

    def __init__(self, **kwargs: Any):
        kwargs.setdefault("processes", 1)
        super().__init__(**kwargs)

    def _theta_update(self) -> None:
        n = self.dimension
        assert n is not None
        for i in range(self.blocks):
            self.thetas[i] = _theta_update_block(
                self.z0s[i], self.z1s[i], self.z2s[i],
                self.u0s[i], self.u1s[i], self.u2s[i],
                self.emp_cov_mat[i], self.degrees[i], self.rho, n,
            )

    def _z_update(self) -> None:
        self._z0_update()
        self._z1_z2_update()

    def _z0_update(self) -> None:
        self.z0s = [
            pf.soft_threshold_odd(self.thetas[i] + self.u0s[i], self.lambd, self.rho)
            for i in range(self.blocks)
        ]

    def _z1_z2_update(self) -> None:
        if self.penalty_function == "perturbed_node":
            # Perturbed node takes consensus targets (theta + u) directly.
            # Inner sub-ADMM (max_iter, eps) defaults from PN_INNER_MAX_ITER
            # and PN_INNER_EPS env vars (fall back to paper defaults 250 / 1e-4).
            for i in range(1, self.blocks):
                a_ij = self.thetas[i - 1] + self.u1s[i - 1]
                a_ji = self.thetas[i] + self.u2s[i]
                self.z1s[i - 1], self.z2s[i] = pf.perturbed_node(
                    a_ij, a_ji, self.beta, self.rho,
                )
        else:
            pen_func = pf.PENALTY_FUNCTIONS[self.penalty_function]
            for i in range(1, self.blocks):
                a = (self.thetas[i] - self.thetas[i - 1]
                     + self.u2s[i] - self.u1s[i - 1])
                e = pen_func(a, self.beta, self.rho)
                summ = (self.thetas[i - 1] + self.thetas[i]
                        + self.u1s[i - 1] + self.u2s[i])
                self.z1s[i - 1] = 0.5 * (summ - e)
                self.z2s[i] = 0.5 * (summ + e)

    def _u_update(self) -> None:
        for i in range(self.blocks):
            self.u0s[i] = self.u0s[i] + self.thetas[i] - self.z0s[i]
        for i in range(1, self.blocks):
            self.u2s[i] = self.u2s[i] + self.thetas[i] - self.z2s[i]
            self.u1s[i - 1] = self.u1s[i - 1] + self.thetas[i - 1] - self.z1s[i - 1]


# ---------------------------------------------------------------------------
# Parallel TVGL worker
# ---------------------------------------------------------------------------

def _parallel_tvgl_worker(
    thetas, z0s, z1s, z2s, u0s, u1s, u2s,
    emp_cov_mat, lambd, beta, rho, degrees,
    indexes, out_queue, prev_pipe, next_pipe,
    proc_index, pen_func, max_iter,
    last=False,
):
    """Multiprocessing worker for parallel TVGL.

    Each worker processes a chunk of blocks and communicates boundary
    variables with neighbors via Pipes. Uses local convergence checking.
    """
    try:
        iteration = 0
        n = len(indexes)
        nn = n if last else n - 1
        thetas_pre = []
        final_thetas = {}
        dimension = thetas[0].shape[0]


        while iteration < max_iter:
            # Exchange Z2/U2 with neighbors
            if next_pipe is not None:
                next_pipe.send((z2s[-1], u2s[-1]))
            if prev_pipe is not None:
                received = prev_pipe.recv()
                if received is None:
                    break
                z2s[0], u2s[0] = received

            # Theta update (Prox_logdet, Hallac convention with per-block degree)
            # end_slice: None for last proc (process all), -1 otherwise (skip last, shared with next)
            end_slice = None if last else -1
            for j, i in zip(indexes[:end_slice], range(nn)):
                deg = degrees[i]
                eta = deg * rho
                a = (z0s[i] + z1s[i] + z2s[i] - u0s[i] - u1s[i] - u2s[i]) / float(deg)
                a_sym = (a + a.T) / 2.0
                m = eta * a_sym - emp_cov_mat[i]
                d, q = np.linalg.eigh(m)
                sqrt_matrix = np.sqrt(d**2 + 4.0 * eta * np.ones(dimension))
                diagonal = np.diag(d) + np.diag(sqrt_matrix)
                thetas[i] = np.real((1.0 / (2.0 * eta)) * q @ diagonal @ q.T)
                final_thetas[j] = thetas[i]

            # Exchange theta with neighbors
            if prev_pipe is not None:
                prev_pipe.send(thetas[0])
            if next_pipe is not None:
                received = next_pipe.recv()
                if received is None:
                    break
                thetas[-1] = received

            # Z0 update
            for i in range(nn):
                z0s[i] = pf.soft_threshold_odd(thetas[i] + u0s[i], lambd, rho)

            # Z1-Z2 update
            if pen_func == "perturbed_node":
                for i in range(1, n):
                    a_ij = thetas[i-1] + u1s[i-1]
                    a_ji = thetas[i] + u2s[i]
                    z1s[i-1], z2s[i] = pf.perturbed_node(
                        a_ij, a_ji, beta, rho,
                    )
            else:
                penalty_fn = pf.PENALTY_FUNCTIONS[pen_func]
                for i in range(1, n):
                    a = thetas[i] - thetas[i-1] + u2s[i] - u1s[i-1]
                    e = penalty_fn(a, beta, rho)
                    summ = thetas[i] + thetas[i-1] + u2s[i] + u1s[i-1]
                    z1s[i-1] = 0.5 * (summ - e)
                    z2s[i] = 0.5 * (summ + e)

            # U0 update
            for i in range(nn):
                u0s[i] = u0s[i] + thetas[i] - z0s[i]

            # U1-U2 update
            for i in range(1, n):
                u1s[i-1] = u1s[i-1] + thetas[i-1] - z1s[i-1]
                u2s[i] = u2s[i] + thetas[i] - z2s[i]

            # Check local stopping criteria
            if iteration > 0 and thetas_pre:
                fro_norm = sum(
                    np.linalg.norm(thetas[i] - thetas_pre[i])
                    for i in range(nn)
                )
                if fro_norm < 1e-4:
                    break

            thetas_pre = list(thetas)
            iteration += 1
            if iteration % 500 == 0 and proc_index == 0:
                print(f"*** Iteration: {iteration} ***")

        # Send poison pills to terminate neighbor pipes
        if next_pipe is not None:
            next_pipe.send(None)
        if prev_pipe is not None:
            prev_pipe.send(None)

        out_queue.put((final_thetas, iteration))
    except Exception as e:
        traceback.print_exc()
        raise e


class ParallelTVGL(BaseGraphicalLasso):
    """Parallel (multi-process) Time-Varying Graphical Lasso solver."""

    def __init__(self, **kwargs: Any):
        super().__init__(**kwargs)
        if self.processes > self.blocks:
            self.processes = self.blocks
        self.chunk = int(np.round(self.blocks / float(self.processes)))
        self.procs: list[Process] = []

    def _init_algorithm(self, max_iter: int = 10000) -> None:
        from multiprocessing import JoinableQueue
        self.results = JoinableQueue()
        self.pipes = [Pipe() for _ in range(self.processes - 1)]
        self.procs = []

        for i in range(self.processes):
            is_last = (i == self.processes - 1)
            if is_last:
                block_slice = slice(self.chunk * i, None)
                idx_range = range(self.chunk * i, self.blocks)
            else:
                block_slice = slice(self.chunk * i, self.chunk * (i + 1) + 1)
                idx_range = range(self.chunk * i, self.chunk * (i + 1) + 1)

            prev_p = self.pipes[i - 1][1] if i > 0 else None
            next_p = self.pipes[i][0] if i < self.processes - 1 else None

            p = Process(
                target=_parallel_tvgl_worker,
                args=(
                    self.thetas[block_slice],
                    self.z0s[block_slice],
                    self.z1s[block_slice],
                    self.z2s[block_slice],
                    self.u0s[block_slice],
                    self.u1s[block_slice],
                    self.u2s[block_slice],
                    self.emp_cov_mat[block_slice],
                    self.lambd, self.beta, self.rho, self.degrees[block_slice],
                    list(idx_range),
                    self.results, prev_p, next_p,
                    i, self.penalty_function,
                    max_iter,
                    is_last,
                ),
            )
            self.procs.append(p)

    def run_algorithm(self, max_iter: int = 10000) -> None:
        """Run parallel ADMM algorithm."""
        self._init_algorithm(max_iter=max_iter)
        start_time = time.time()

        for p in self.procs:
            p.start()

        results = {}
        for _ in range(self.processes):
            result, iteration = self.results.get()
            results.update(result)
            self.results.task_done()
        self.results.join()

        for i in results:
            self.thetas[i] = results[i]
        for p in self.procs:
            p.join()

        self.iteration = iteration
        self.run_time = f"{time.time() - start_time:.3g}"
        self._final_tuning(True, max_iter)

    def _terminate_processes(self) -> None:
        for p in self.procs:
            p.terminate()


# ---------------------------------------------------------------------------
# Static GL worker
# ---------------------------------------------------------------------------

def _static_gl_worker(args):
    """Worker for static GL (independent per block)."""
    theta, z0, u0, emp_cov, rho, lambd, eta, dimension, max_iter = args
    try:
        theta_pre = None
        for iteration in range(max_iter):
            # Theta update (Prox_logdet, Hallac convention)
            a = z0 - u0
            a_sym = (a + a.T) / 2.0
            m = eta * a_sym - emp_cov
            d, q = np.linalg.eigh(m)
            sqrt_matrix = np.sqrt(d**2 + 4.0 * eta * np.ones(dimension))
            diagonal = np.diag(d) + np.diag(sqrt_matrix)
            theta = np.real((1.0 / (2.0 * eta)) * q @ diagonal @ q.T)
            # Z update
            z0 = pf.soft_threshold_odd(theta + u0, lambd, rho)
            # U update
            u0 = u0 + theta - z0
            # Check stopping criteria
            if iteration > 0 and theta_pre is not None:
                if np.linalg.norm(theta - theta_pre) < 1e-5:
                    break
            theta_pre = theta.copy()
    except Exception as e:
        traceback.print_exc()
        raise e
    return theta


class StaticGL(BaseGraphicalLasso):
    """Static Graphical Lasso (independent per block, no temporal penalty)."""

    def __init__(self, **kwargs: Any):
        kwargs["beta"] = 0.0
        super().__init__(**kwargs)
        self.degrees = [1] * self.blocks  # degree=1 for static GL (only z0)
        self.iteration = "n/a"
        self.penalty_function = "n/a"

    def run_algorithm(self, max_iter: int = 10000) -> None:
        start_time = time.time()
        n = self.dimension
        assert n is not None
        eta = 1.0 * self.rho  # degree=1

        inputs = [
            (self.thetas[i], self.z0s[i], self.u0s[i],
             self.emp_cov_mat[i], self.rho,
             self.lambd, eta, n, max_iter)
            for i in range(self.blocks)
        ]

        with ProcessPoolExecutor(max_workers=self.processes) as pool:
            self.thetas = list(pool.map(_static_gl_worker, inputs))

        self.run_time = f"{time.time() - start_time:.3g}"
        self.thetas = [np.round(theta, self.roundup) for theta in self.thetas]


class SingleGL(BaseGraphicalLasso):
    """Single-block Graphical Lasso (whole dataset as one block)."""

    def __init__(self, **kwargs: Any):
        kwargs["length_of_slice"] = -1
        kwargs["beta"] = 0.0
        kwargs.setdefault("processes", 1)
        super().__init__(**kwargs)
        self.degrees = [1]  # degree=1 for single GL (only z0)
        self.iteration = "n/a"
        self.penalty_function = "n/a"
        self.e = 1e-7

    def _theta_update(self) -> None:
        a = self.z0s[0] - self.u0s[0]
        n = self.dimension
        assert n is not None
        eta = 1.0 * self.rho  # degree=1
        a_sym = (a + a.T) / 2.0
        m = eta * a_sym - self.emp_cov_mat[0]
        d, q = np.linalg.eigh(m)
        sqrt_matrix = np.sqrt(d**2 + 4.0 * eta * np.ones(n))
        diagonal = np.diag(d) + np.diag(sqrt_matrix)
        self.thetas[0] = np.real((1.0 / (2.0 * eta)) * q @ diagonal @ q.T)

    def _z_update(self) -> None:
        self.z0s[0] = pf.soft_threshold_odd(
            self.thetas[0] + self.u0s[0], self.lambd, self.rho,
        )

    def _u_update(self) -> None:
        self.u0s[0] = self.u0s[0] + self.thetas[0] - self.z0s[0]

    def temporal_deviations(self) -> None:
        self.deviations = np.array([0.0])
        self.norm_deviations = np.array([0.0])
        self.dev_ratio = 0.0
