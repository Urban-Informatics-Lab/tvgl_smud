"""
Penalty functions for TVGL ADMM updates.

All functions are vectorized using NumPy operations. Penalty functions are used
for the Z1/Z2 temporal consistency update, while soft_threshold_odd is used
for the Z0 sparsity update.

Reference: Hallac et al., "Network Inference via the Time-Varying Graphical
Lasso" (2017), https://arxiv.org/abs/1703.01958
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


def soft_threshold_odd(
    A: NDArray[np.float64], lambd: float, rho: float
) -> NDArray[np.float64]:
    """Off-diagonal soft-thresholding for the Z0 (sparsity) update.

    Applies element-wise soft-thresholding to off-diagonal entries only.
    The diagonal passes through unpenalized, allowing the precision matrix
    diagonal to float freely (reflecting true conditional variance).


    Raw off-diagonal Theta_ij values are not directly
    interpretable as partial correlations. Use thetas_to_partial_correlations()
    from tvgl.hyperparams to convert:
        partial_corr_ij = -Theta_ij / sqrt(Theta_ii * Theta_jj)

    Args:
        A: Input matrix (theta + u0).
        lambd: Sparsity regularization parameter.
        rho: ADMM penalty parameter.

    Returns:
        Thresholded matrix with original diagonal preserved.
    """
    threshold = lambd / rho
    # Soft-threshold off-diagonal elements
    result = np.sign(A) * np.maximum(np.abs(A) - threshold, 0.0)
    # Restore diagonal from input (do NOT penalize diagonal)
    np.fill_diagonal(result, np.diag(A))
    return result


def element_wise(
    A: NDArray[np.float64], beta: float, rho: float
) -> NDArray[np.float64]:
    """Element-wise L1 penalty (temporal consistency).

    Applies soft-thresholding to all elements.

    Args:
        A: Difference matrix for temporal penalty.
        beta: Temporal consistency parameter.
        rho: ADMM penalty parameter.

    Returns:
        Thresholded matrix.
    """
    eta = 2.0 * beta / rho
    return np.sign(A) * np.maximum(np.abs(A) - eta, 0.0)


def group_lasso(
    A: NDArray[np.float64], beta: float, rho: float
) -> NDArray[np.float64]:
    """Group Lasso L2 penalty (temporal consistency).

    Applies column-wise group soft-thresholding.

    Args:
        A: Difference matrix for temporal penalty.
        beta: Temporal consistency parameter.
        rho: ADMM penalty parameter.

    Returns:
        Group-thresholded matrix.
    """
    eta = 2.0 * beta / rho
    n = A.shape[0]
    result = np.zeros((n, n))
    col_norms = np.linalg.norm(A, axis=0)  # L2 norm of each column
    mask = col_norms > eta
    # Apply group thresholding only to columns above threshold
    scale = np.zeros(n)
    scale[mask] = 1.0 - eta / col_norms[mask]
    result = A * scale[np.newaxis, :]
    return result


def laplacian(
    A: NDArray[np.float64], beta: float, rho: float
) -> NDArray[np.float64]:
    """Laplacian (L2-squared) penalty (temporal consistency).

    Applies element-wise shrinkage: e = A / (1 + 4*beta/rho).
    Unlike L1/L2 which zero out small changes, Laplacian shrinks ALL
    changes smoothly toward zero — networks evolve continuously.

    Following Hallac et al. (2017):
        e = (a_ij - a_ji) / (1 + 2*alpha*eta)
    where a_ij, a_ji are upper-triangular vectors from DIFFERENT blocks.
    In matrix form this is simply A / (1 + 2*eta) since a_ij - a_ji
    computes the temporal difference, which is what A already represents.

    Args:
        A: Difference matrix for temporal penalty.
        beta: Temporal consistency parameter.
        rho: ADMM penalty parameter.

    Returns:
        Shrunk difference matrix (same shape, all entries reduced).
    """
    eta = 2.0 * beta / rho
    return A / (1.0 + 2.0 * eta)


def l_infinity(
    A: NDArray[np.float64], beta: float, rho: float
) -> NDArray[np.float64]:
    """L-infinity penalty (temporal consistency).

    Proximal operator for the L-inf norm. The prox of the L-inf norm
    is: x - eta * proj_{L1_ball}(x / eta), which is equivalent to
    soft-thresholding with a threshold found via the L1 ball projection.

    Args:
        A: Difference matrix for temporal penalty.
        beta: Temporal consistency parameter.
        rho: ADMM penalty parameter.

    Returns:
        L-inf penalized matrix.
    """
    eta = 2.0 * beta / rho
    # Proximal operator: x - eta * proj_{L1_ball}(x / eta)
    # This is equivalent to: prox_{eta * ||.||_inf}(A)
    # Using Moreau decomposition: prox_{f}(x) = x - eta * prox_{f*/eta}(x/eta)
    # where f* of L-inf is L1, so prox_{L1/eta} is soft-thresholding
    return A - eta * _project_l1_ball(A / eta, radius=1.0)


def _project_l1_ball(
    A: NDArray[np.float64], radius: float = 1.0
) -> NDArray[np.float64]:
    """Project matrix onto L1 ball (element-wise, treating matrix as vector).

    Uses the efficient algorithm from Duchi et al. (2008).

    Args:
        A: Input matrix.
        radius: Radius of L1 ball.

    Returns:
        Projected matrix.
    """
    flat = A.flatten()
    abs_flat = np.abs(flat)

    if np.sum(abs_flat) <= radius:
        return A.copy()

    # Sort in descending order
    mu = np.sort(abs_flat)[::-1]
    cumsum = np.cumsum(mu)
    rho_candidates = mu - (cumsum - radius) / np.arange(1, len(mu) + 1)
    rho_idx = np.max(np.where(rho_candidates > 0)[0])
    theta = (cumsum[rho_idx] - radius) / (rho_idx + 1)

    result = np.sign(flat) * np.maximum(abs_flat - theta, 0.0)
    return result.reshape(A.shape)


def perturbed_node(
    A_ij: NDArray[np.float64],
    A_ji: NDArray[np.float64],
    beta: float,
    rho: float,
    max_iter: int | None = None,
    eps: float | None = None,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Perturbed Node (row-column overlap) penalty via sub-ADMM.

    Matches Hallac's Prox_node_penalty (inferGraphPN.py:1060-1097).

    The perturbed node penalty penalizes temporal changes per-node (column),
    identifying WHICH nodes (variables) changed their coupling structure
    between consecutive time blocks:
        ψ_PN(Δ) = min_{V: V+W=Δ, V=W^T} Σ_i ||V_i||_2

    No closed-form proximal operator exists, so this runs a small inner
    ADMM loop with variables:
        V: The structured perturbation (group-lasso penalized per column)
        W: Auxiliary variable (ensures V = W^T symmetry)
        theta_1, theta_2: The output z-variables for the two blocks

    The inner ADMM constraints are:
        V + W = theta_1 - theta_2   (V captures structured difference)
        V = W^T                      (symmetry)

    Args:
        A_ij: Consensus target for block i (theta_i + u_i from outer ADMM).
        A_ji: Consensus target for block j (theta_j + u_j from outer ADMM).
        beta: Temporal consistency parameter (outer ADMM).
        rho: ADMM penalty parameter (outer ADMM).
        max_iter: Maximum inner ADMM iterations (default 250).
        eps: Convergence tolerance for inner dual updates.

    Returns:
        Tuple of (z1, z2): updated z-variables for blocks i and j.
    """
    import os
    if max_iter is None:
        max_iter = int(os.environ.get("PN_INNER_MAX_ITER", "250"))
    if eps is None:
        eps = float(os.environ.get("PN_INNER_EPS", "1e-4"))

    n = A_ij.shape[0]
    I = np.eye(n)

    # Inner ADMM parameters: rho_sub = rho/2 (eta = 0.5), V-update eta = beta/(2*rho)
    v_eta = beta / (2.0 * rho)
    sys_eta = 0.5  # rho_sub / rho_outer = (rho/2) / rho

    # C = [I, -I, I] is n x 3n
    # C^T C = [[I, -I, I], [-I, I, -I], [I, -I, I]]  (3n x 3n)
    # We need to solve: (C^T C + sys_eta * I_{3n}) Z = -C^T D + sys_eta * A
    # Precompute the factored matrix
    C = np.zeros((n, 3 * n))
    C[:, :n] = I
    C[:, n:2*n] = -I
    C[:, 2*n:] = I
    Ct = C.T
    CtC_plus_etaI = Ct @ C + sys_eta * np.eye(3 * n)
    # Pre-factor for repeated solves (Cholesky or LU)
    from scipy.linalg import cho_factor, cho_solve
    cho = cho_factor(CtC_plus_etaI)

    # Initialize sub-ADMM variables
    V = np.ones((n, n)) / n
    W = np.ones((n, n)) / n
    U1 = np.ones((n, n)) / n  # dual for constraint: V + W = theta_1 - theta_2
    U2 = np.ones((n, n)) / n  # dual for constraint: V = W^T
    theta_1 = np.copy(V)
    theta_2 = np.copy(V)

    for k in range(max_iter):
        # V-update: proximal of group lasso (L2 column norm)
        # A_v = ((theta_1 - theta_2 - W - U1) + (W^T - U2)) / 2
        A_v = ((theta_1 - theta_2 - W - U1) + (W.T - U2)) / 2.0
        V = _prox_group_lasso_columns(A_v, v_eta)

        # W, theta_1, theta_2 update: solve linear system
        # Stack: [W; theta_1; theta_2] (each n x n, stacked as 3n x n)
        # RHS = -C^T * D + sys_eta * A_stack
        # where D = V + U1, A_stack = [(V + U2)^T; A_ij; A_ji]
        D = V + U1
        A_stack = np.zeros((3 * n, n))
        A_stack[:n, :] = (V + U2).T
        A_stack[n:2*n, :] = A_ij
        A_stack[2*n:, :] = A_ji

        rhs = -Ct @ D + sys_eta * A_stack
        Z = cho_solve(cho, rhs)
        W = Z[:n, :]
        theta_1 = Z[n:2*n, :]
        theta_2 = Z[2*n:, :]

        # Dual variable updates
        deltaU1 = (V + W) - (theta_1 - theta_2)
        deltaU2 = V - W.T

        # Check convergence on dual residuals
        if (np.linalg.norm(deltaU1, 'fro') < eps
                and np.linalg.norm(deltaU2, 'fro') < eps):
            U1 = U1 + deltaU1
            U2 = U2 + deltaU2
            break

        U1 = U1 + deltaU1
        U2 = U2 + deltaU2

    return theta_1, theta_2


def _prox_group_lasso_columns(
    A: NDArray[np.float64], eta: float
) -> NDArray[np.float64]:
    """Proximal operator for group lasso with L2 column norms.

    prox_{eta * Σ_i ||·_i||_2}(A) applies column-wise soft-thresholding:
        Z_i = max(0, 1 - eta/||A_i||_2) * A_i

    Matches Hallac's Prox_twonorm (inferGraphPN.py:1021-1024).
    """
    col_norms = np.linalg.norm(A, axis=0)
    scale = np.maximum(0.0, 1.0 - eta / np.maximum(col_norms, 1e-12))
    return A * scale[np.newaxis, :]


# Mapping from penalty index to function name
PENALTY_MAP = {
    1: "element_wise",
    2: "group_lasso",
    3: "laplacian",
    4: "l_infinity",
    5: "perturbed_node",
}

PENALTY_FUNCTIONS = {
    "element_wise": element_wise,
    "group_lasso": group_lasso,
    "laplacian": laplacian,
    "l_infinity": l_infinity,
    "perturbed_node": perturbed_node,
}
