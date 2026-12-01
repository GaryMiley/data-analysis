"""Fit external count thresholds using the LabVIEW analysis notebook."""

from __future__ import annotations

import numpy as np
from scipy.optimize import curve_fit
from scipy.special import ndtr


def photon_histogram(values):
    values = np.asarray(values)
    values = values[np.isfinite(values) & (values > 0)]
    if not values.size:
        return np.zeros(1, dtype=np.int64)
    last = int(values.max())
    if last > 1_000_000:
        raise ValueError("计数超出整数直方图可处理的范围。")
    # Match the notebook's integer bins and its cutoff at int(max(counts)).
    return np.bincount(values[values <= last].astype(np.int64), minlength=last + 1)


def _gaussian(x, amplitude, mean, sigma):
    return amplitude * np.exp(-.5 * ((x - mean) / sigma) ** 2)


def _double_gaussian(x, *parameters):
    return _gaussian(x, *parameters[:3]) + _gaussian(x, *parameters[3:])


def gaussian_curve(x, peak):
    return _gaussian(x, peak["amplitude"], peak["mean"], peak["sigma"])


def _initial_cut(x, probability, prior_cut):
    if prior_cut is not None and np.isfinite(prior_cut):
        cut = int(prior_cut)
        if 0 < cut < len(x) and probability[:cut].any() and probability[cut:].any():
            return cut
    # Use the notebook's between-class variance criterion when there is no
    # usable manual starting threshold for this archive.
    left = np.cumsum(probability)[:-1]
    right = 1 - left
    selected = (left > 0) & (right > 1e-12)
    if not selected.any():
        raise ValueError("有效正计数只落在一个箱，无法估计两个高斯峰。")
    moment = np.cumsum(probability * x)
    separation = np.full(len(left), -np.inf)
    separation[selected] = (moment[:-1][selected] - left[selected] * moment[-1]) ** 2 / (
        left[selected] * right[selected])
    return int(np.argmax(separation)) + 1


def fit_histogram(x, frequency, prior_cut=None):
    x, frequency = (np.asarray(values, dtype=float) for values in (x, frequency))
    if (x.ndim != 1 or len(x) < 6 or x.shape != frequency.shape
            or not np.isfinite([x, frequency]).all() or np.any(frequency < 0)
            or not np.array_equal(x, np.arange(len(x))) or np.count_nonzero(frequency) < 2):
        raise ValueError("有效正计数不足，无法做双高斯拟合。")
    probability = frequency / frequency.sum()
    split = _initial_cut(x, probability, prior_cut)
    peaks = [int(np.argmax(probability[:split])), split + int(np.argmax(probability[split:]))]
    seed = [value for peak in peaks
            for value in (probability[peak], peak, np.sqrt(peak) / 2 if peak else 1)]
    try:
        parameters, _ = curve_fit(_double_gaussian, x, probability, p0=seed)
    except (ValueError, RuntimeError, FloatingPointError) as error:
        raise ValueError("双高斯拟合未收敛。") from error
    low, high = sorted(parameters.reshape(2, 3), key=lambda peak: peak[1])
    if not np.isfinite(parameters).all() or any(
        a <= 0 or not 0 <= center <= x[-1] or abs(sigma) < 1e-9 for a, center, sigma in (low, high)
    ):
        raise ValueError("双高斯参数无效，无法报告测得的阈值。")
    low = (float(low[0]), float(low[1]), float(abs(low[2])))
    high = (float(high[0]), float(high[1]), float(abs(high[2])))
    support = x[int(low[1]):int(high[1])]
    if not support.size:
        raise ValueError("两个高斯峰之间没有可搜索的整数箱。")
    crossing_guess = float(support[np.argmin(abs(_gaussian(support, *low) - _gaussian(support, *high)))])
    candidates = np.linspace(crossing_guess - 10, crossing_guess + 20, 200)

    a0, m0, s0 = low
    a1, m1, s1 = high
    # Analytic Gaussian integrals, equivalent to the notebook's quad calls.
    integral_low = a0 * s0 * np.sqrt(2 * np.pi) * (ndtr((candidates - m0) / s0) - ndtr(-m0 / s0))
    integral_high = a1 * s1 * np.sqrt(2 * np.pi) * ndtr((m1 - candidates) / s1)
    objective = (integral_low + integral_high) / 2
    best = int(np.argmax(objective))
    return {
        "threshold": float(candidates[best]), "initial_threshold": split,
        "intersection_guess": crossing_guess, "labview_score": float(objective[best]),
        "gaussians": [{"amplitude": a, "mean": m, "sigma": s} for a, m, s in (low, high)],
    }

