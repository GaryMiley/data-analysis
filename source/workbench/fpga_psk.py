"""Analyze paired and isolated-atom recapture on a Rydberg PSK scan."""

from __future__ import annotations

from datetime import datetime
import json

import numpy as np

from fpga_psk_drift import analyze_drift


_RESAMPLES = 320
_CONFIDENCE = (.025, .975)


def _axes(batch):
    axes = batch.grid.axes()
    if len(axes) != 2 or batch.grid.kind != "grid":
        return None
    frequency = [i for i, axis in enumerate(axes)
                 if "1013" in axis["name"].lower() and axis["unit"].lower() == "mhz"]
    phase = [i for i, axis in enumerate(axes)
             if "psk" in axis["name"].lower() and axis["unit"].lower() in {"deg", "°", "degree", "degrees"}]
    if len(frequency) == len(phase) == 1 and frequency[0] != phase[0]:
        return frequency[0], phase[0]
    return None


def _groups(run, size):
    return [(group, channels) for group, channels in run.groups.items() if len(channels) == size
            and all(run.has_array(f"{group}_{key}") for key in ("counts", "loading_num", "reloading_num"))]


def psk_available(run, batch):
    return bool(batch is not None and _axes(batch) is not None and run.parse.get("mode") == "destructive"
                and run.bright == 0 and run.parse.get("internal_readouts") == 1
                and _groups(run, 1) and _groups(run, 2))


def _fraction(numerator, denominator):
    return np.divide(numerator, denominator, out=np.full(np.shape(denominator), np.nan), where=denominator > 0)


def _nullable(values):
    return [float(value) if np.isfinite(value) else None for value in values]


def _point_summary(numerator, shots):
    return {"numerator": int(numerator), "shots": int(shots), "value": float(numerator / shots) if shots else None}


def _group_data(run, batch, size):
    groups = {}
    for group, channels in _groups(run, size):
        c = run.array(f"{group}_counts")[batch.sl]
        expected_shape = batch.last - batch.first, 1, 2 ** size
        if c.shape != expected_shape or not np.issubdtype(c.dtype, np.integer) or np.any(c < 0):
            raise ValueError(f"{group} 的 PSK 位串计数与扫描批次不一致。")
        c = c[:, 0, :]
        loaded = run.array(f"{group}_loading_num")[batch.sl]
        recaptured = run.array(f"{group}_reloading_num")[batch.sl]
        if not np.array_equal(c.sum(axis=1), loaded) or not np.array_equal(c[:, 0], recaptured):
            raise ValueError(f"{group} 的装载和回捕计数与位串定义不一致。")
        groups[group] = {
            "id": group, "channels": list(channels), "counts": c, "loaded": loaded,
            "label": f"Ch {channels[0]}" if size == 1 else "原子对 [" + ", ".join(map(str, channels)) + "]",
        }
    return groups


def _pool(groups, name):
    return {
        "id": "pooled", "label": name,
        "channels": list(dict.fromkeys(ch for group in groups.values() for ch in group["channels"])),
        "counts": sum(group["counts"] for group in groups.values()),
        "loaded": sum(group["loaded"] for group in groups.values()),
    }


def _heatmaps(groups, cell_index, shape):
    result = []
    for group in groups.values():
        n = np.bincount(cell_index, weights=group["counts"][:, 0], minlength=np.prod(shape)).reshape(shape).astype(int)
        d = np.bincount(cell_index, weights=group["loaded"], minlength=np.prod(shape)).reshape(shape).astype(int)
        result.append({key: group[key] for key in ("id", "label", "channels")} |
                      {"values": [_nullable(row) for row in _fraction(n, d)], "numerator": n.tolist(), "shots": d.tolist()})
    return result


def _interval(samples):
    values = np.asarray(samples)
    values = values[np.isfinite(values)]
    return np.quantile(values, _CONFIDENCE).tolist() if len(values) >= _RESAMPLES / 2 else None


def _indistinguishable(samples, reference):
    values = np.asarray(samples) - np.asarray(reference)
    values = values[np.isfinite(values)]
    return len(values) >= _RESAMPLES / 2 and np.quantile(values, .025) <= 0


def _bootstrap(groups, cell_index, rounds, shape, round_pattern):
    unique, rows = np.unique(rounds, return_inverse=True)
    size = np.prod(shape)
    flat = rows * size + cell_index
    planned = np.bincount(round_pattern, minlength=size)
    complete = (np.bincount(flat, minlength=len(unique) * size).reshape(len(unique), size) == planned).all(axis=1)
    count = int(complete.sum())
    if count < 5:
        return [None] * len(groups)
    # Each resample draws whole scan rounds for both maps, preserving within-round correlations.
    rng = np.random.default_rng(195220)
    weights = rng.multinomial(count, np.full(count, 1 / count), size=_RESAMPLES).astype(float)
    output = []
    for group in groups:
        n, d = (np.bincount(flat, weights=values, minlength=len(unique) * size).reshape(len(unique), size)[complete]
                for values in (group["counts"][:, 0], group["loaded"]))
        output.append(_fraction(weights @ n, weights @ d).reshape(-1, *shape))
    return output


def _float_setting(request, name):
    value = request.get(name)
    if value is None or value == "":
        return None
    value = float(value)
    if not np.isfinite(value):
        raise ValueError("频率范围和最低回捕率需要有限数值。")
    return value


def _working_point(frequencies, phases, single_map, pair_map, samples, limits):
    columns = []
    single = np.array(single_map["values"], dtype=float)
    pair = np.array(pair_map["values"], dtype=float)
    single_samples, pair_samples = samples
    mean_samples = None if pair_samples is None else pair_samples.mean(axis=1)
    std_samples = None if pair_samples is None else pair_samples.std(axis=1)
    pair_shots = np.asarray(pair_map["shots"])
    ranges = np.logical_and(frequencies >= limits["freq_min"], frequencies <= limits["freq_max"])
    high, reference = [], None
    for i, frequency in enumerate(frequencies):
        values = pair[:, i]
        present = values[np.isfinite(values)]
        single_present = np.isfinite(single[:, i])
        best_phase = int(np.nanargmax(single[:, i])) if single_present.any() else None
        columns.append({
            "frequency": float(frequency),
            "mean": float(present.mean()) if present.size else None,
            "std": float(present.std()) if present.size else None,
            "low": float(np.quantile(present, .1)) if present.size else None,
            "shots": int(pair_shots[:, i].sum()),
            "pair_phase_count": int(present.size), "single_phase_count": int(single_present.sum()), "eligible": False,
            "mean_ci": None if mean_samples is None else _interval(mean_samples[:, i]),
            "std_ci": None if std_samples is None else _interval(std_samples[:, i]),
            "phase": None if best_phase is None else float(phases[best_phase]),
            "single_value": None if best_phase is None else float(single[best_phase, i]),
        })
        if ranges[i] and present.size == len(phases):
            high.append(i)
    floor = limits["min_survival"]
    if high:
        if floor is None:
            reference = max(high, key=lambda i: columns[i]["mean"])
            high = [i for i in high if i == reference or (
                mean_samples is not None and _indistinguishable(mean_samples[:, reference], mean_samples[:, i])
            )]
        else:
            high = [i for i in high if columns[i]["mean"] >= floor]
    for i in high:
        columns[i]["eligible"] = True
    working = {
        "selected_single": single_map["id"], "selected_pair": pair_map["id"],
        "frequency_metric": "pair_p00", "phase_metric": "single_recapture",
        "threshold": floor, "threshold_method": "near_best" if floor is None else "minimum",
        "reference_frequency": None if reference is None else float(frequencies[reference]),
        "reference_mean": None if reference is None else columns[reference]["mean"],
        "uncertainty": "bootstrap_complete_rounds" if mean_samples is not None else None,
        "columns": columns, "frequency": None, "phase": None, "pair_value": None, "single_value": None,
        "pair_ci": None, "single_ci": None, "candidates": [], "phase_candidates": [],
    }
    if not high:
        return working, None
    selected = min(high, key=lambda i: (columns[i]["std"], -columns[i]["mean"], i))
    ties = [i for i in high if np.isclose(columns[i]["std"], columns[selected]["std"], atol=1e-12)
            or (std_samples is not None and _indistinguishable(std_samples[:, i], std_samples[:, selected]))]
    working.update(frequency=float(frequencies[selected]), candidates=[float(frequencies[i]) for i in ties])
    available = np.flatnonzero(np.isfinite(single[:, selected]))
    if not available.size:
        return working, None
    phase_index = int(np.nanargmax(single[:, selected]))
    phase_ties = [i for i in available
                  if np.isclose(single[i, selected], single[phase_index, selected], atol=1e-12)
                  or (single_samples is not None
                      and _indistinguishable(single_samples[:, phase_index, selected], single_samples[:, i, selected]))]
    working.update({
        "phase": float(phases[phase_index]),
        "single_value": float(single[phase_index, selected]),
        "single_ci": None if single_samples is None else _interval(single_samples[:, phase_index, selected]),
        "pair_value": float(pair[phase_index, selected]),
        "pair_ci": None if pair_samples is None else _interval(pair_samples[:, phase_index, selected]),
        "phase_candidates": [float(phases[i]) for i in phase_ties],
    })
    return working, phase_index * len(frequencies) + selected


def _diagnostics(run, batch, groups, cell_index, shape, selected):
    sample_key = next((key for key in ("sample_num", "experiment_num") if run.has_array(key)), None)
    samples = run.array(sample_key)[batch.sl] if sample_key else None
    diagnostics, maps = [], []
    points = int(np.prod(shape))
    for group in groups.values():
        totals = np.zeros((points, 4), dtype=np.int64)
        np.add.at(totals, cell_index, group["counts"])
        joint = totals.sum(axis=1)
        counts = totals.sum(axis=0) if selected is None else totals[selected]
        shots = counts.sum()
        a, b = group["channels"]
        attempts = None
        if samples is not None and samples.shape == (len(cell_index), len(run.channel_ids)):
            rated = samples[:, [run.channel_ids.index(a), run.channel_ids.index(b)]]
            if np.all((rated == 0) | (rated == 1)):
                eligible = rated.all(axis=1)
                if np.all(group["loaded"] <= eligible):
                    attempts = np.bincount(cell_index[eligible], minlength=points)
        loading_den = 0 if attempts is None else (attempts.sum() if selected is None else attempts[selected])
        fields = {"id": group["id"], "label": group["label"], "channels": [a, b]}
        diagnostics.append({
            **fields,
            "scope": "all_points" if selected is None else "selected_point",
            "loading": _point_summary(shots, loading_den),
            "states": {f"{index:02b}": _point_summary(value, shots) for index, value in enumerate(counts)},
            "side_survival": [
                {"channel": a, **_point_summary(counts[0] + counts[1], shots)},
                {"channel": b, **_point_summary(counts[0] + counts[2], shots)},
            ],
        })
        maps.append({
            **fields,
            "shots": joint.reshape(shape).tolist(),
            "attempts": None if attempts is None else attempts.reshape(shape).tolist(),
            "counts": {f"{index:02b}": value.reshape(shape).tolist() for index, value in enumerate(totals.T)},
        })
    return diagnostics, maps


def _session_timing(run, segments):
    try:
        session = json.loads(run.archive.read(run.path / "session.json"))
    except (AttributeError, KeyError, OSError, ValueError):
        return None
    if not isinstance(session, dict):
        return None
    timing = {"start": session.get("first_data_utc"), "end": session.get("ended_utc"),
              "basis": "archive_session_bounds"}
    if len(segments) != 1 or segments[0]["trials"] < 2 or run.parse.get("skip_lines", 0):
        return timing
    try:
        events = (json.loads(line) for line in run.archive.read(run.path / "experiment_events.jsonl").splitlines())
        counts = [event["completed_sequences"] for event in events if event["kind"] == "sequence_boundary_stop"]
        seconds = (datetime.fromisoformat(timing["end"]) - datetime.fromisoformat(timing["start"])).total_seconds()
    except (KeyError, OSError, TypeError, ValueError):
        return timing
    if counts == [segments[0]["trials"]] and seconds > 0:
        timing["hours_per_sample_estimated"] = seconds / (counts[0] - 1) / 3600
    return timing


def analyze_psk(run, request):
    batch_id = request.get("batch") or next(iter(run.batches), None)
    batch = run.batches.get(batch_id)
    if not psk_available(run, batch):
        raise ValueError("这次实验缺少带单位的 1013/PSK 二维点表或单双原子回捕计数。")
    f_axis, p_axis = _axes(batch)
    frequencies = np.asarray(batch.grid.values[f_axis])
    phases = np.asarray(batch.grid.values[p_axis])
    shape = len(phases), len(frequencies)
    points = batch.grid.points
    grid_cells = (np.searchsorted(phases, points[:, p_axis]) * len(frequencies)
                  + np.searchsorted(frequencies, points[:, f_axis]))
    planned_cells = grid_cells[batch.grid.to_grid]
    cell_index = planned_cells[batch.point_index]
    p_index, f_index = np.divmod(cell_index, len(frequencies))
    single_groups, pair_groups = _group_data(run, batch, 1), _group_data(run, batch, 2)
    both = [
        {"pooled": _pool(single_groups, "合并单原子"), **single_groups},
        {"pooled": _pool(pair_groups, "合并双原子"), **pair_groups},
    ]
    choices = [request.get("single_group") or "pooled", request.get("pair_group") or "pooled"]
    if any(choice not in groups for groups, choice in zip(both, choices, strict=True)):
        raise ValueError("所选的单双原子组不在这次实验里。")
    maps = [_heatmaps(groups, cell_index, shape) for groups in both]
    selected = [groups[choice] for groups, choice in zip(both, choices, strict=True)]
    selected_maps = [next(item for item in group_maps if item["id"] == choice)
                     for group_maps, choice in zip(maps, choices, strict=True)]
    limits = {name: _float_setting(request, name) for name in ("freq_min", "freq_max", "min_survival")}
    for key, default in [("freq_min", frequencies[0]), ("freq_max", frequencies[-1])]:
        if limits[key] is None:
            limits[key] = float(default)
    if limits["freq_min"] > limits["freq_max"] or (
        limits["min_survival"] is not None and not 0 <= limits["min_survival"] <= 1
    ):
        raise ValueError("请检查 1013 频率范围和 0–100% 的双原子 P₀₀ 平均值下限。")
    segments = run.meta["layout"]["segments"] if hasattr(run, "meta") else [batch.segment]
    offset = sum(segment["trials"] for segment in segments[:batch.segment_index])
    round_pattern = np.repeat(planned_cells, int(batch.segment["per_point"]))
    rounds = (np.arange(batch.first, batch.last) - offset) // len(round_pattern)
    samples = _bootstrap(selected, cell_index, rounds, shape, round_pattern)
    working, best_point = _working_point(frequencies, phases, *selected_maps, samples, limits)
    warnings = [
        "先按双原子 P₀₀ 选频率，再按单原子回捕率选相位。过远失谐时也可能得到高而平的列，可用独立的共振范围约束搜索。",
        "P₀₀ 表示起初两颗均装载、最后两颗均回捕。内态制备需要关激发对照和独立的状态选择性读出。",
    ]
    if working["frequency"] is None:
        warnings.append("搜索范围内没有满足筛选并覆盖全部相位的频率列。")
    else:
        coverage = next(column["single_phase_count"] for column in working["columns"]
                        if column["frequency"] == working["frequency"])
        if not coverage:
            warnings.append("建议频率下没有单原子有效读出，暂无法选择相位。")
        elif coverage < len(phases):
            warnings.append(f"建议频率下单原子共有 {coverage}/{len(phases)} 个有效相位，建议相位取自已测点。")
    if samples[0] is None:
        warnings.append("完整采集轮次数较少，未估计工作点统计区间。")
    block_size = request.get("block_size", 10)
    roi = request.get("drift_roi") or {}
    method = request.get("drift_method") or "dual_threshold"
    outer = _float_setting(request, "drift_outer_threshold")
    inner = _float_setting(request, "drift_inner_threshold")
    drift = analyze_drift(frequencies, phases, f_index, p_index, selected[1]["counts"][:, 0],
                          selected[1]["loaded"], rounds, block_size, roi, expected_order=round_pattern,
                          phase_period=180, method=method, outer_threshold=.65 if outer is None else outer,
                          inner_threshold=.50 if inner is None else inner)
    drift.update(metric="pair_p00", group=selected[1]["id"])
    if timing := _session_timing(run, segments):
        drift["timing"] = timing
        if spacing := timing.get("hours_per_sample_estimated"):
            for block in drift.get("blocks", ()):
                block["elapsed_hours"] = (batch.first + block["sample_mid"]) * spacing
    diagnostics, diagnostic_maps = _diagnostics(run, batch, pair_groups, cell_index, shape, best_point)
    return {
        "mode": "psk", "name": run.name, "archive": run.archive.path.name, "batch": batch.id,
        "frequencies": frequencies.tolist(), "phases": phases.tolist(), "phase_period": 180,
        "single": maps[0], "pair": maps[1], "working": working, "drift": drift,
        "diagnostics": diagnostics, "diagnostic_maps": diagnostic_maps,
        "settings": {**limits, "single_group": choices[0], "pair_group": choices[1],
                     "block_size": block_size, "drift_roi": roi, "drift_method": method,
                     "drift_outer_threshold": drift.get("outer_threshold"),
                     "drift_inner_threshold": drift.get("inner_threshold")},
        "warnings": warnings,
    }
