"""Track PSK recapture minima in nonoverlapping blocks of complete scan rounds."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.ndimage import label


_METHODS = {"fixed_5x5", "dual_threshold"}
_WINDOW = (5, 5)
_ROI_KEYS = ("freq_min", "freq_max", "phase_min", "phase_max")


def _region(f, phase, overrides, period, method):
    known = f[0] <= 108.3 and f[-1] >= 110.5 and phase[0] <= 30 and phase[-1] >= 150
    whole_phase = phase[0], phase[0] + period if period else phase[-1]
    if method == "fixed_5x5" and known:
        defaults = 108.3, 110.5, 120, 30 if period else phase[-1]
    elif method == "dual_threshold" and known:
        defaults = max(f[0], 107.9), min(f[-1], 110.9), *whole_phase
    else:
        defaults = f[0], f[-1], *whole_phase
    values = [float(default if overrides.get(key) is None else overrides[key])
              for key, default in zip(_ROI_KEYS, defaults, strict=True)]
    phase_span = values[3] - values[2]
    if (not np.all(np.isfinite(values)) or values[0] > values[1]
            or (abs(phase_span) > period if period else phase_span < 0)):
        raise ValueError("低谷搜索范围无效。相位范围最多可覆盖一个周期。")
    return dict(zip(_ROI_KEYS, values, strict=True))


def _coords(f, phase, bounds, period):
    columns = np.flatnonzero((f >= bounds["freq_min"]) & (f <= bounds["freq_max"]))
    start, stop = bounds["phase_min"], bounds["phase_max"]
    if not period:
        rows = np.flatnonzero((phase >= start) & (phase <= stop))
        return rows, columns, phase[rows], False
    delta = (phase - start) % period
    span = period if np.isclose(abs(stop - start), period) else (stop - start) % period
    rows = np.flatnonzero(delta <= span + 1e-9)
    rows = rows[np.argsort(delta[rows], kind="stable")]
    offset = phase[0] + (start - phase[0]) % period
    return rows, columns, offset + delta[rows], np.isclose(span, period)


def _round_ranges(rounds, sites, point_count, size, expected_order):
    """Use complete scan passes with the same readout order and no gap inside a block."""
    starts = np.r_[0, np.flatnonzero(np.diff(rounds)) + 1]
    stops = np.r_[starts[1:], rounds.size]
    complete = []
    for start, stop in zip(starts, stops, strict=True):
        order = sites[start:stop]
        if expected_order is None:
            if order.size != point_count or np.unique(order).size != point_count:
                continue
            expected_order = order
        if np.array_equal(order, expected_order):
            complete.append((int(rounds[start]), int(start), int(stop)))
    chunks = []
    first = 0
    for i, item in enumerate(complete):
        if i and item[0] != complete[i - 1][0] + 1:
            first = i
        if i - first + 1 == size:
            chunks.append(complete[first:i + 1])
            first = i + 1
    return chunks, len(complete), int(rounds[-1] - rounds[0] + 1) - size * len(chunks)


def _edges(points):
    mid = (points[1:] + points[:-1]) / 2
    return np.r_[2 * points[0] - mid[0], mid, 2 * points[-1] - mid[-1]]


def _minimum_window(rates, rows, columns, angles, wrap_period):
    if len(rows) < 5 or len(columns) < 5:
        return None
    if wrap_period:
        rows = np.r_[rows, rows[:4]]
        angles = np.r_[angles, angles[:4] + wrap_period]
    averages = sliding_window_view(rates[np.ix_(rows, columns)], _WINDOW).mean(axis=(-1, -2))
    if not np.isfinite(averages).any():
        return None
    iy, ix = np.unravel_index(np.nanargmin(averages), averages.shape)
    return (rows[iy:iy + 5], columns[ix:ix + 5], angles[iy:iy + 5],
            float(averages[iy, ix]), _edges(angles)[[iy, iy + 5]])


def _phase_components(mask, connect_seam):
    components, n = label(mask, structure=np.ones((3, 3), dtype=int))
    if not connect_seam:
        return components
    roots = np.arange(n + 1)

    def root(i):
        while roots[i] != i:
            i = roots[i]
        return i

    for column, first in enumerate(components[0]):
        if first:
            neighbors = components[-1, max(0, column - 1):column + 2]
            for last in neighbors:
                if last:
                    roots[root(last)] = root(first)
    return np.array([root(i) for i in range(n + 1)])[components]


def _template_seed(reference, f, phase, coords, bounds, period, overrides):
    # Start from the reference scan's 5×5 region in the central phase neighborhood.
    rows, columns, angles, full = coords
    seed_roi = _region(f, phase, overrides, period, "fixed_5x5")
    seed_roi["freq_min"] = max(seed_roi["freq_min"], bounds["freq_min"])
    seed_roi["freq_max"] = min(seed_roi["freq_max"], bounds["freq_max"])
    rr, cc, aa, whole = _coords(f, phase, seed_roi, period)
    keep = np.isin(rr, rows)
    window = _minimum_window(reference, rr[keep], cc, aa[keep], period if whole and full and keep.all() else None)
    if window is None:
        window = _minimum_window(reference, rows, columns, angles, period if full else None)
    seed = np.zeros(reference.shape, dtype=bool)
    if window is not None:
        seed[np.ix_(window[0], window[1])] = True
    elif np.isfinite(view := reference[np.ix_(rows, columns)]).any():
        y, x = np.unravel_index(np.nanargmin(view), view.shape)
        seed[rows[y], columns[x]] = True
    return seed[np.ix_(rows, columns)]


def _window_result(rates, f, coords, period):
    rows, columns, angles, full = coords
    best = _minimum_window(rates, rows, columns, angles, period if full else None)
    if best is None:
        return {"warning": "当前区间没有 25 个格点均有效的 5×5 窗口。"}
    _, selected, phase_values, mean, y_edges = best
    x_edges = _edges(f)[[selected[0], selected[-1] + 1]]
    return {"center": float(f[selected].mean()), "phase_center": float(phase_values.mean()),
            "mean_p00": mean, "overlay": {"box": dict(zip(("x0", "x1", "y0", "y1"),
                                                          map(float, (*x_edges, *y_edges)), strict=True))}}


def _threshold_result(rates, f, phase, coords, period, seed, outer, inner):
    rows, columns, angles, full = coords
    values = rates[np.ix_(rows, columns)]
    components = _phase_components(np.isfinite(values) & (values <= outer), bool(period and full))
    overlaps = np.bincount(components[seed], minlength=1)
    overlaps[0] = 0
    if not overlaps.max():
        return {"warning": "外阈值内没有与参考低谷重叠的连通区域。"}
    shell = components == overlaps.argmax()
    core = shell & (values <= inner)
    yy, xx = np.nonzero(core)
    outer_mask, inner_mask = np.zeros_like(rates, dtype=bool), np.zeros_like(rates, dtype=bool)
    outer_mask[np.ix_(rows, columns)] = shell
    inner_mask[np.ix_(rows, columns)] = core
    result = {"outer_cells": int(shell.sum()), "inner_cells": len(xx),
              "overlay": {"outer": outer_mask.tolist(), "inner": inner_mask.tolist()}}
    if len(xx) < 3:
        return {**result, "warning": "外圈内低于内阈值的有效格点少于 3 个。"}
    if period:
        vector = np.exp(2j * np.pi * phase[rows[yy]] / period).mean()
        phase_center = float((np.angle(vector) * period / (2 * np.pi)) % period) if abs(vector) > 1e-9 else None
    else:
        phase_center = float(angles[yy].mean())
    result.update(center=float(f[columns[xx]].mean()), phase_center=phase_center,
                  mean_p00=float(values[yy, xx].mean()))
    if shell[:, [0, -1]].any() or (not full and shell[[0, -1], :].any()):
        result["warning"] = "外圈触及搜索边界，中心仅按区域内的格点计算。"
    return result


def _grid(sites, values, start, stop, shape):
    return np.bincount(sites[start:stop], weights=values[start:stop],
                       minlength=int(np.prod(shape))).astype(np.int64).reshape(shape)


def _rates(n, d):
    return np.divide(n, d, out=np.full(n.shape, np.nan), where=d > 0)


def analyze_drift(frequencies, phases, freq_index, phase_index, numerator, denominator,
                  round_index, block_size=10, roi=None, *, expected_order=None, phase_period=180,
                  method="dual_threshold", outer_threshold=.65, inner_threshold=.50):
    """Find low-return centers using a fixed window or a seeded double threshold."""
    f, phase = np.asarray(frequencies, dtype=float), np.asarray(phases, dtype=float)
    fi, pi, n, d, rounds = map(np.asarray, (freq_index, phase_index, numerator, denominator, round_index))
    size = int(block_size)
    if size not in (10, 20) or size != float(block_size):
        raise ValueError("每个漂移时间块可选 10 或 20 轮完整扫描。")
    if method not in _METHODS:
        raise ValueError("低谷定位可选固定 5×5 或双阈值。")
    outer = inner = None
    if method == "dual_threshold":
        outer, inner = float(outer_threshold), float(inner_threshold)
        if not 0 <= inner < outer <= 1:
            raise ValueError("内层阈值必须低于外层阈值，两者都应在 0%–100% 内。")
    if phase_period is not None and (not np.isfinite(phase_period) or phase_period <= 0):
        raise ValueError("相位周期应为正数。")
    if f.ndim != 1 or phase.ndim != 1 or f.size < 2 or phase.size < 2:
        raise ValueError("低谷追踪需要频率 × 相位的二维扫描。")
    if (not all(np.isfinite(axis).all() and (np.diff(axis) > 0).all() for axis in (f, phase))
            or any(a.ndim != 1 or a.shape != rounds.shape for a in (fi, pi, n, d, rounds))
            or any(a.dtype.kind not in "iu" for a in (fi, pi, rounds))
            or any(a.dtype.kind not in "biu" for a in (n, d))
            or np.any((n < 0) | (d < n)) or np.any(rounds < 0) or np.any(np.diff(rounds.astype(np.int64)) < 0)
            or np.any((fi < 0) | (fi >= len(f))) or np.any((pi < 0) | (pi >= len(phase)))):
        raise ValueError("逐次计数、坐标或扫描轮次不一致。")
    bounds = _region(f, phase, roi or {}, phase_period, method)
    coords = _coords(f, phase, bounds, phase_period)
    rows, columns, _, _ = coords
    shape = len(phase), len(f)
    sites = pi.astype(np.intp) * len(f) + fi.astype(np.intp)
    point_count = len(f) * len(phase)
    if expected_order is not None:
        expected_order = np.asarray(expected_order)
        if (expected_order.ndim != 1 or expected_order.dtype.kind not in "iu"
                or not np.array_equal(np.unique(expected_order), np.arange(point_count))):
            raise ValueError("完整扫描轮次的点表与热图坐标不一致。")
    chunks, complete, excluded = (
        _round_ranges(rounds, sites, point_count, size, expected_order) if rounds.size else ([], 0, 0)
    )
    result = {"available": False, "reason": None, "roi": bounds, "block_size": size, "method": method,
              "outer_threshold": outer, "inner_threshold": inner,
              "complete_rounds": complete, "excluded_rounds": excluded, "resolution_mhz": float(np.median(np.diff(f))),
              "reference": None, "blocks": [], "warnings": []}
    if phase_period and phase[-1] - phase[0] >= phase_period:
        result["reason"] = "相位点表覆盖多个等效周期，需先汇总等效相位的计数。"
        return result
    if len(rows) < 2 or len(columns) < 2:
        result["reason"] = "低谷搜索范围至少需要两个频率点和两个相位点。"
        return result
    if not chunks:
        result["reason"] = f"没有可连续凑成 {size} 轮的完整同序扫描。"
        return result
    result["available"] = True
    grids = [(_grid(sites, n, chunk[0][1], chunk[-1][2], shape),
              _grid(sites, d, chunk[0][1], chunk[-1][2], shape)) for chunk in chunks]
    reference_map = _rates(sum(g[0] for g in grids), sum(g[1] for g in grids))
    if method == "dual_threshold":
        seed = _template_seed(reference_map, f, phase, coords, bounds, phase_period, roi or {})

        def locate(rates):
            return _threshold_result(rates, f, phase, coords, phase_period, seed, outer, inner)
    else:
        def locate(rates):
            return _window_result(rates, f, coords, phase_period)

    ref = locate(reference_map)
    if ref.get("center") is not None:
        result["reference"] = {"kind": method, "center": ref["center"], "phase_center": ref["phase_center"]}
    elif ref.get("warning"):
        result["warnings"].append("合并时间块未定位到参考中心。" + ref["warning"])
    for chunk, (gn, gd) in zip(chunks, grids, strict=True):
        first, last = chunk[0][0] + 1, chunk[-1][0] + 1
        rates = _rates(gn, gd)
        block = dict.fromkeys(("center", "phase_center", "mean_p00", "outer_cells", "inner_cells",
                               "warning", "overlay"))
        block.update(first_round=first, last_round=last, round=(first + last) / 2,
                     sample_mid=(chunk[0][1] + chunk[-1][2] - 1) / 2,
                     map={"values": np.where(gd > 0, rates, None).tolist(),
                          "numerator": gn.tolist(), "shots": gd.tolist()})
        block.update(locate(rates))
        result["blocks"].append(block)
    return result
