"""Shared diagnostics for fitted models."""

import numpy as np


def aicc(deviance, points, parameters):
    correction = 2 * parameters * (parameters + 1) / (points - parameters - 1)
    return deviance + 2 * parameters + correction


def conditional_covariance(result, points):
    """Approximate covariance at the selected model, scaled for residual dispersion."""
    if points <= len(result.x):
        return None
    _, singular, vectors = np.linalg.svd(result.jac, full_matrices=False)
    if len(singular) != len(result.x) or singular[-1] <= singular[0] * 1e-8:
        return None
    scale = max(1.0, 2 * result.cost / (points - len(result.x)))
    inverse = vectors.T / singular
    return scale * inverse @ inverse.T
