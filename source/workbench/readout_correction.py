"""Constrained least-squares correction of state-detection errors."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import minimize
from scipy.stats import binom


@dataclass(frozen=True)
class ReadoutFit:
    probabilities: NDArray[np.float64]
    fitted_observed: NDArray[np.float64]
    residual_squared: float
    optimality_gap: float


def excitation_count_matrix(
    atom_count: int, excitation_fidelity: float, ground_fidelity: float
) -> NDArray[np.float64]:
    """Return P(observed count | true count) for independent, identical sites.

    Rows and columns are ordered from zero to atom_count excitations.
    """
    if not isinstance(atom_count, (int, np.integer)) or atom_count < 0:
        raise ValueError("atom_count must be a nonnegative integer")
    if not (0 <= excitation_fidelity <= 1 and 0 <= ground_fidelity <= 1):
        raise ValueError("both fidelities must be in [0, 1]")

    matrix = np.empty((atom_count + 1, atom_count + 1))
    for excited in range(atom_count + 1):
        ground = atom_count - excited
        detected = binom.pmf(np.arange(excited + 1), excited, excitation_fidelity)
        false_positives = binom.pmf(np.arange(ground + 1), ground, 1 - ground_fidelity)
        matrix[:, excited] = np.convolve(detected, false_positives)
    return matrix


def _project_simplex(vector: NDArray[np.float64]) -> NDArray[np.float64]:
    ordered = np.sort(vector)[::-1]
    thresholds = (np.cumsum(ordered) - 1) / np.arange(1, vector.size + 1)
    cutoff = np.flatnonzero(ordered > thresholds)[-1]
    projected = np.maximum(vector - thresholds[cutoff], 0)
    return projected / projected.sum()


def infer_distribution(
    matrix: ArrayLike,
    observed: ArrayLike,
    *,
    tolerance: float = 1e-10,
    max_iterations: int = 20_000,
) -> ReadoutFit:
    """Fit min ||M @ V - W||² over nonnegative V with unit sum.

    M[i, j] is P(observed bin i | true bin j). W contains the observed
    probabilities in the same row order. The returned gap bounds the error
    in the objective value, up to floating-point rounding. Raise RuntimeError
    if the gap remains above tolerance after the projected-gradient steps.
    """
    matrix = np.asarray(matrix, dtype=float)
    observed = np.asarray(observed, dtype=float)
    if matrix.ndim != 2 or 0 in matrix.shape:
        raise ValueError("matrix must be a nonempty two-dimensional array")
    if observed.shape != (matrix.shape[0],):
        raise ValueError("observed must contain one probability per row of matrix")
    if not (np.isfinite(tolerance) and tolerance > 0):
        raise ValueError("tolerance must be finite and positive")
    if not isinstance(max_iterations, (int, np.integer)) or max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if (
        not np.isfinite(matrix).all()
        or np.any(matrix < 0)
        or not np.allclose(matrix.sum(axis=0), 1, rtol=0, atol=1e-8)
    ):
        raise ValueError("each column of matrix must be a probability distribution")
    if (
        not np.isfinite(observed).all()
        or np.any(observed < 0)
        or not np.isclose(observed.sum(), 1, rtol=0, atol=1e-8)
    ):
        raise ValueError("observed must be a probability distribution")

    def objective(probabilities):
        residual = matrix @ probabilities - observed
        return residual @ residual, 2 * (matrix.T @ residual)

    bin_count = matrix.shape[1]
    ones = np.ones(bin_count)
    initial = ones / bin_count
    fit = minimize(
        objective,
        initial,
        jac=True,
        method="SLSQP",
        bounds=[(0, 1)] * bin_count,
        constraints={"type": "eq", "fun": lambda v: v.sum() - 1, "jac": lambda v: ones},
        options={"ftol": 1e-14, "maxiter": min(1000, max_iterations)},
    )
    probabilities = _project_simplex(fit.x) if np.isfinite(fit.x).all() else initial
    residual_squared, gradient = objective(probabilities)
    # The minimum of the gradient's linear form over the simplex is its smallest entry.
    gap = float(probabilities @ (gradient - gradient.min()))

    if gap > tolerance:
        step = 0.5 / np.linalg.norm(matrix, ord=2) ** 2
        for _ in range(max_iterations):
            probabilities = _project_simplex(probabilities - step * gradient)
            residual_squared, gradient = objective(probabilities)
            gap = float(probabilities @ (gradient - gradient.min()))
            if gap <= tolerance:
                break

    if gap > tolerance:
        raise RuntimeError(f"Optimality gap {gap:.3g} exceeds tolerance {tolerance:.3g}")
    return ReadoutFit(probabilities, matrix @ probabilities, float(residual_squared), gap)
