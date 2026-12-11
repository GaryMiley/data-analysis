"""Estimate centers and widths for count-based frequency scans with dips."""

from itertools import combinations
import math

import numpy as np
from scipy.optimize import least_squares
from scipy.signal import find_peaks
from scipy.special import xlogy

from arm_daily.fit_quality import aicc, conditional_covariance


FREQUENCY_UNITS = {"hz", "khz", "mhz", "ghz"}


def fit_dips(x, counts, shots, unit, *, reject=lambda _reason: None):
    x, counts, shots = (np.asarray(a, dtype=float) for a in (x, counts, shots))
    valid = np.isfinite(x) & np.isfinite(counts) & np.isfinite(shots) & (shots > 0) & (counts >= 0) & (counts <= shots)
    order = np.argsort(x[valid], kind="stable")
    x, counts, shots = (a[valid][order] for a in (x, counts, shots))
    if len(x) < 12:
        return reject(f"有读出且分母大于零的频率点不足 12 个（实有 {len(x)} 个）。")
    if np.any(np.diff(x) <= 0):
        return reject("频率轴有重复点，需先确认点位分组。")
    y = counts / shots
    origin, span = x[0], x[-1] - x[0]
    z = (x - origin) / span
    step = float(np.median(np.diff(z)))
    smooth = np.convolve(np.pad(y, (2, 2), mode="edge"), [1/9, 2/9, 3/9, 2/9, 1/9], mode="valid")
    locations, properties = find_peaks(-smooth, prominence=.018, distance=3)
    if not len(locations):
        return reject("有效频率范围内没有分辨出候选谱谷。")
    dips = locations[np.argsort(properties["prominences"])[::-1]][:4]
    baseline = float(np.average(y, weights=shots))
    ceiling = float(np.clip(np.quantile(y, .85), .03, .995))
    dense = np.linspace(0, 1, 400)
    candidates = []

    def deviance(prediction):
        p = np.clip(prediction, 1e-8, 1 - 1e-8)
        value = 2 * shots * (xlogy(y, y / p) + xlogy(1 - y, (1 - y) / (1 - p)))
        return np.sign(p - y) * np.sqrt(np.maximum(0, value))

    def solve(family, num, tilted):
        offset = 2 if tilted else 1
        parameter_count = offset + 3 * num
        if len(z) <= parameter_count + 1:
            return None
        num_seeds = [tuple((i,)) for i in dips] if num == 1 else list(combinations(dips, num))
        if not num_seeds:
            return None

        def predict(v, p):
            out = np.full_like(v, p[0])
            if tilted:
                out += p[1] * (v - .5)
            for depth, center, width in p[offset:].reshape(-1, 3):
                fraction = (v - center) / width
                shape = 1 / (1 + 4 * fraction**2) if family == "lorentzian" else np.exp(-4 * math.log(2) * fraction**2)
                out -= depth * shape
            return out

        low = [0] + ([-.5] if tilted else []) + [0, 0, max(step, .001)] * num
        high = [1.2] + ([.5] if tilted else []) + [1, 1, 1] * num
        best = None
        fitted_grid = None
        for seeds in num_seeds:
            terms = [(float(np.clip(ceiling - smooth[i], .02, .85)), z[i],
                      max(step * 3, .12 if num == 2 else .16)) for i in sorted(seeds)]
            initial = [ceiling] + ([0] if tilted else []) + [v for term in terms for v in term]
            result = least_squares(lambda p: deviance(predict(z, p)), initial, bounds=(low, high), max_nfev=300)
            if result.success and (best is None or result.cost < best.cost):
                curve = predict(dense, result.x)
                if np.all((curve >= -.0001) & (curve <= 1.0001)):
                    best, fitted_grid = result, curve
        if best is None:
            return None
        terms = best.x[offset:].reshape(-1, 3)
        physical_order = np.argsort(terms[:, 1])
        covariance = conditional_covariance(best, len(x))
        centers = {}
        intervals = {}
        units = {}
        centers_uncertainty = []
        for i, j in enumerate(physical_order, 1):
            _, center, width = terms[j]
            name = f"center_{i}"
            centers[name] = float(origin + span * center)
            centers[f"fwhm_{i}"] = float(span * width)
            units[name] = units[f"fwhm_{i}"] = unit
            if covariance is not None:
                for field, dim in ((name, 1), (f"fwhm_{i}", 2)):
                    k = offset + 3*j + dim
                    if not best.active_mask[k]:
                        margin = 1.96 * float(np.sqrt(covariance[k, k])) * span
                        intervals[field] = [centers[field] - margin, centers[field] + margin]
                centers_uncertainty.append(intervals.get(name))
        issue = ""
        if num == 2:
            left, right = (offset + 3*j+1 for j in physical_order)
            centers["splitting"] = centers["center_2"] - centers["center_1"]
            units["splitting"] = unit
            if covariance is not None:
                margin = 1.96 * math.sqrt(max(0.0, covariance[left, left] + covariance[right, right]
                                             - 2 * covariance[left, right])) * float(span)
                intervals["splitting"] = [centers["splitting"] - margin, centers["splitting"] + margin]
            minima, _ = find_peaks(-fitted_grid, prominence=.005)
            if (len(minima) < 2 or centers["splitting"] < 2*step*span or len(centers_uncertainty) != 2
                or not all(centers_uncertainty) or centers_uncertainty[0][1] >= centers_uncertainty[1][0]):
                issue = "两个谷无法独立定位"
        residuals = y - predict(z, best.x)
        return {"model": ("double_" if num == 2 else "single_") + family,
                "family": family, "count": num, "baseline": "linear" if tilted else "constant",
                "score": float(aicc(2 * best.cost, len(x), parameter_count)), "limit": issue,
                "parameters": centers, "units": units, "intervals": intervals,
                "x": (origin + span*dense).tolist(), "y": fitted_grid.tolist(),
                "residuals": residuals.tolist(), "residual_x": x.tolist(),
                "residual_rms": float(np.sqrt(np.mean(residuals**2))), "points": len(x)}

    for family in ("lorentzian", "gaussian"):
        for num in (1, 2):
            flat, tilted = (solve(family, num, use_slope) for use_slope in (False, True))
            # A weak improvement does not justify a tilted baseline.
            if tilted and (not flat or flat["limit"] and not tilted["limit"]
                           or not tilted["limit"] and tilted["score"] + 2 < flat["score"]):
                candidates.append(tilted)
            elif flat:
                candidates.append(flat)
    accepted = sorted((c for c in candidates if not c["limit"]), key=lambda c: c["score"])
    if not accepted:
        return reject("候选谷的中心、宽度或间距未能可靠约束。")
    chosen = accepted[0]
    single = next((c for c in accepted if c["count"] == 1), None)
    if chosen["count"] == 2 and single and single["score"] - chosen["score"] < 6:
        chosen = single
    null_score = aicc(float(np.sum(deviance(baseline)**2)), len(x), 1)
    if null_score - chosen["score"] < 6:
        return reject("谱谷模型相对常量模型的 AICc 改善不足。")
    return chosen | {
        "aicc_gain": float(null_score - chosen["score"]), "phase_origin": None,
        "models": [{**{key: c[key] for key in ("model", "score", "limit", "baseline", "parameters", "units", "intervals",
                                               "residual_rms")}, "selected": c is chosen}
                   for c in sorted(candidates, key=lambda c: c["score"])],
        "alternatives": [{key: c[key] for key in ("model", "x", "y")}
                         for c in accepted if c is not chosen and c["count"] == chosen["count"]],
    }
