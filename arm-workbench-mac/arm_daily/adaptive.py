"""Fit protocol-specific observables from verified readout statistics."""

import math
import re
from collections import Counter

import numpy as np
from scipy.optimize import least_squares

from arm_daily.fit_quality import aicc as _aicc, conditional_covariance
from arm_daily.spectra import FREQUENCY_UNITS, fit_dips


TIME_SECONDS = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "ms": 1e-3, "s": 1.0}
ANGLE_RADIANS = {"deg": math.pi / 180, "°": math.pi / 180, "degree": math.pi / 180,
                 "度": math.pi / 180, "rad": 1.0}
FIT_REVISION = 6
COVERAGE_BASE_REVISION = 4
SAMPLES_FREQUENCY_FRACTION = .46
# Version 4 capped the frequency search at 22 cycles per scan.
LEGACY_MAX_CYCLES = 22.0
EXTENDED_SEARCH_MIN_POINTS = math.ceil(LEGACY_MAX_CYCLES / SAMPLES_FREQUENCY_FRACTION) + 1
DRIVE_STAGE = re.compile(r"^(?:x(?:_?[0-9]*pi(?:[/_]\d(?:pi)?)?|_pulse)|mw(?:\d|[_/]pulse|_[0-9/]+pi)*"
                         r"|psk(?:_addr)?|(?:global|globe)_420)$")


def analysis_protocol(report, axis_name):
    plan = report.get("plan", {})
    axis = next((item for item in plan.get("axes", ()) if item["name"] == axis_name), {})
    unit = axis.get("unit")
    name = axis_name.lower()
    stage_names = [str(stage).lower() for stage in plan.get("stages", ())]
    stages = " ".join(stage_names)
    phase_axis = bool(re.search(r"phi|phase|angle", name))
    analysis_rotation = bool(re.search(r"x_pi_2|analysis|parity", stages))
    if phase_axis and (analysis_rotation or name.startswith("analysis_phase")):
        return "parity"
    if unit not in TIME_SECONDS:
        return None
    if re.search(r"echo|refocus", name + " " + stages) and re.search(r"tau|delay|wait|ramsey|echo", name):
        return "echo"
    if re.search(r"ramsey|free_evolution", name) and re.search(r"ramsey|\bmw1\b.*\bmw2\b", stages):
        bindings = [str(item["stage"]).lower() for item in axis.get("bindings", [])]
        if bindings and all(re.search(r"phase|z_operation|z_phi", stage) for stage in bindings):
            return "phase_control"
        return "ramsey"
    bindings = axis.get("bindings", [])
    targets = [str(binding.get("stage", "")).lower() for binding in bindings]
    if targets and all(re.search(r"addressing_z|z_operation", stage) for stage in targets):
        for target in targets:
            if target not in stage_names:
                return None
            at = stage_names.index(target)
            if (any(DRIVE_STAGE.fullmatch(stage) for stage in stage_names[:at])
                    and any(DRIVE_STAGE.fullmatch(stage) for stage in stage_names[at + 1:])):
                return "phase_control"
    if bindings and all(
            DRIVE_STAGE.fullmatch(target) and
            (binding.get("field") == "duration_ns" and not target.startswith("psk")
             or binding.get("field") == "template_params.inputs.t_420" and target.startswith("psk"))
            for target, binding in zip(targets, bindings, strict=True)):
        drives = [stage for stage in stage_names if DRIVE_STAGE.fullmatch(stage)]
        return "rabi" if len(drives) == 1 and len(targets) == 1 else "drive_duration"
    if ("rabi" in stages
            or name in {"t_420", "t_microwave"} and re.search(r"psk_addr|rydberg|mw_pulse", stages)):
        if not re.search(r"circuit|ramsey|phase|cz|echo", stages):
            return "rabi"
    return None


def _conditional_errors(result, points):
    covariance = conditional_covariance(result, points)
    return np.sqrt(np.diag(covariance)) if covariance is not None else None


def _envelope_limit(result, points, score, baseline):
    tau = result.x[-1]
    if not .10 < tau < 30 or result.active_mask[-1]:
        return "衰减时间触及搜索边界"
    errors = _conditional_errors(result, points)
    if errors is None or tau - 1.96 * errors[-1] <= 0 or tau + 1.96 * errors[-1] >= 30:
        return "衰减时间在当前扫描范围内约束不足"
    if baseline is not None and baseline - score < 3:
        return "相对无衰减曲线的 AICc 改善不足"
    return ""


def adaptive_fit(x, y, shots, protocol, unit, *, probability=False, width=0, reject=lambda _reason: None):
    """Choose among supported envelopes, with a constant-only reference."""
    x, y, shots = map(lambda values: np.asarray(values, dtype=float), (x, y, shots))
    present = np.isfinite(x) & np.isfinite(y) & np.isfinite(shots) & (shots > 0)
    x, y, shots = (array[present] for array in (x, y, shots))
    order = np.argsort(x, kind="stable")
    x, y, shots = (array[order] for array in (x, y, shots))
    if len(x) < 8:
        return reject(f"有读出且分母大于零的点不足 8 个（实有 {len(x)} 个）。")
    if len(np.unique(x)) != len(x):
        return reject("横轴有重复点，需先确认点位分组。")
        return None
    span = x[-1] - x[0]
    t = (x - x[0]) / span
    if probability:
        posterior = (y * shots + .5) / (shots + 1)
        sigma = np.sqrt(posterior * (1 - posterior) / (shots + 1))
        bounds = (0, 1, .65)
    else:
        posterior = (y * shots + 0) / (shots + 1)
        sigma = np.sqrt((1 - posterior**2) / (shots + 1))
        bounds = (-1, 1, 1.1)
    low, high, amplitude_max = bounds
    constant = np.average(y, weights=1 / sigma**2)
    flat = _aicc(float(np.sum(((y - constant) / sigma)**2)), len(x), 1)
    fmin = .80
    sample_bound = SAMPLES_FREQUENCY_FRACTION / float(np.median(np.diff(t)))
    search_bound = max(LEGACY_MAX_CYCLES, SAMPLES_FREQUENCY_FRACTION * (len(t) - 1))
    fmax = min(sample_bound, search_bound)
    if fmax <= fmin:
        return reject("扫描步长与范围不足以搜索周期。")
    grid = np.linspace(fmin, fmax, max(48, int(12 * fmax)))

    def seed(frequency):
        u = 2 * np.pi * frequency * t
        design = np.column_stack((np.ones(len(t)), np.cos(u), np.sin(u)))
        coeff = np.linalg.lstsq(design / sigma[:, None], y / sigma, rcond=None)[0]
        error = (design @ coeff - y) / sigma
        return float(error @ error), float(frequency), coeff

    guesses = sorted((seed(frequency) for frequency in grid), key=lambda entry: entry[0])
    peaks = []
    for guess in guesses:
        if all(abs(guess[1] - item[1]) >= .35 for item in peaks):
            peaks.append(guess)
        if len(peaks) == 3:
            break
    angle = ANGLE_RADIANS.get(unit)
    fixed = width * angle * span / (2 * np.pi) if protocol == "parity" and width >= 2 and angle else None
    if fixed and fixed >= fmin and fixed < fmax:
        peaks.insert(0, seed(fixed))
    else:
        fixed = None

    def predict(times, params, power, frequency=None):
        offset, amplitude, phase = params[:3]
        if frequency is None:
            frequency = params[3]
        envelope = np.exp(-(times / params[-1])**power) if power else 1
        return offset + amplitude * envelope * np.cos(2 * np.pi * frequency * times + phase)

    models = {"cosine": 0}
    if protocol in {"ramsey", "echo", "rabi", "drive_duration"} and len(x) >= 10:
        models.update(exponential=1, gaussian=2)
    ranked = []
    for model, power in models.items():
        choices = [None] if model != "cosine" or fixed is None else [None, fixed]
        for harmonic_frequency in choices:
            best = None
            for _, f, coeff in peaks if harmonic_frequency is None else [seed(harmonic_frequency)]:
                phase = math.atan2(-coeff[2], coeff[1])
                initial = [float(np.clip(coeff[0], low + 1e-6, high - 1e-6)),
                           min(amplitude_max - 1e-6, max(.001, math.hypot(coeff[1], coeff[2]))), phase]
                lower = [low, 0, -4*np.pi]
                upper = [high, amplitude_max, 4*np.pi]
                if harmonic_frequency is None:
                    initial.append(f)
                    lower.append(fmin)
                    upper.append(fmax)
                if power:
                    initial.append(.8)
                    lower.append(.08)
                    upper.append(30.)
                try:
                    result = least_squares(lambda params: (predict(t, params, power, harmonic_frequency) - y) / sigma,
                                           initial, bounds=(lower, upper), max_nfev=320)
                except (ValueError, RuntimeError, ArithmeticError):
                    continue
                if result.success and (best is None or result.cost < best.cost):
                    best = result
            if best is None:
                continue
            name = "phase_harmonic" if harmonic_frequency is not None else model
            ranked.append((_aicc(2 * best.cost, len(x), len(best.x)), name, power, harmonic_frequency, best))
    if not ranked:
        return reject("候选模型均未收敛。")
    ranked.sort(key=lambda item: item[0])
    baseline = next((item[0] for item in ranked if item[1] == "cosine"), None)
    limits = [_envelope_limit(item[4], len(x), item[0], baseline) if item[2] else "" for item in ranked]
    chosen_index = next((index for index, limit in enumerate(limits) if not limit), None)
    if chosen_index is None:
        return reject("候选模型的参数未得到约束。")
    score, model, power, frequency, chosen = ranked[chosen_index]
    params = chosen.x
    free_frequency = frequency is None
    frequency = params[3] if free_frequency else frequency
    if flat - score < 6:
        return reject("振荡模型相对常量模型的 AICc 改善不足。")
    if free_frequency and (frequency <= fmin * 1.015 or frequency >= fmax * .985):
        return reject("拟合周期接近扫描范围或步长设定的搜索边界。")
    period = float(span / frequency)
    curve_x = np.linspace(x[0], x[-1], min(1600, max(240, math.ceil(32*frequency))))
    curve_y = predict((curve_x - x[0]) / span, params, power, None if free_frequency else frequency)
    if np.any(curve_y < low - .10) or np.any(curve_y > high + .10):
        return reject("拟合曲线超出读出量的物理范围。")
    raw_residuals = y - predict(t, params, power, None if free_frequency else frequency)
    residual_rms = float(np.sqrt(np.mean(raw_residuals**2)))
    if free_frequency and frequency > LEGACY_MAX_CYCLES and residual_rms > params[1]:
        return reject("高频候选的残差超过半个峰峰幅度，当前数据不足以确认周期。")
    parameters = {"period": period, "phase_rad": float((params[2] + np.pi) % (2*np.pi) - np.pi),
                  "offset": float(params[0])}
    units = {"period": unit, "phase_rad": "rad"}
    if protocol == "parity":
        parameters["contrast"] = float(params[1])
        if not free_frequency:
            parameters["harmonic"] = width
    else:
        parameters["peak_to_peak"] = float(2 * params[1])
    if unit in TIME_SECONDS and protocol in {"rabi", "ramsey", "echo"}:
        key = "rabi_frequency_hz" if protocol == "rabi" else "fringe_frequency_hz"
        parameters[key] = 1 / (TIME_SECONDS[unit] * period)
        units[key] = "Hz"
        if protocol == "rabi":
            parameters["half_period"] = period / 2
            units["half_period"] = unit
    if power:
        key = {"ramsey":"T2_star","echo":"T2_echo"}.get(protocol, "decay")
        parameters[key] = float(params[-1] * span)
        units[key] = unit
    intervals = {}
    errors = None if np.any(chosen.active_mask) else _conditional_errors(chosen, len(x))
    if errors is not None:
        derivatives = {"offset": (0, 1), "contrast": (1, 1), "peak_to_peak": (1, 2)}
        if free_frequency:
            derivatives["period"] = (3, span / frequency**2)
            if protocol == "rabi" and unit in TIME_SECONDS:
                derivatives["half_period"] = (3, span / (2 * frequency**2))
            if unit in TIME_SECONDS:
                derivatives.update({name: (3, 1 / (TIME_SECONDS[unit] * span))
                                    for name in ("rabi_frequency_hz", "fringe_frequency_hz")})
        if power:
            derivatives[key] = (len(params) - 1, span)
        for name, (index, slope) in derivatives.items():
            if name not in parameters:
                continue
            value, margin = parameters[name], float(1.96 * errors[index] * slope)
            if math.isfinite(margin) and (name == "offset" or value > margin):
                intervals[name] = [value - margin, value + margin]
    weak_envelope = bool(power and (params[-1] > 2 or key not in intervals
                                    or intervals[key][1] - intervals[key][0] > parameters[key]))
    return {"model": model, "x": curve_x.tolist(), "y": curve_y.tolist(), "parameters": parameters,
            "weak_envelope": weak_envelope,
            "intervals": intervals, "units": units, "phase_origin": float(x[0]), "residual_x": x.tolist(),
            "residuals": raw_residuals.tolist(), "points": len(x), "aicc_gain": float(flat - score),
            "models": [{"model": item[1], "score": float(item[0]), "selected": index == chosen_index,
                        "limit": limits[index]} for index, item in enumerate(ranked)],
            "residual_rms": residual_rms}


def _matching_plan_axis(report, axis):
    planned = report.get("plan", {}).get("axes", [])
    if len(planned) != 1 or axis.get("unit") not in TIME_SECONDS:
        return None
    compiled = planned[0]
    if axis["name"] == compiled["name"]:
        return None
    if axis["name"].strip().lower() not in {"t", "time", "duration", "pulse_time"}:
        return None
    actual, expected = axis.get("values", []), compiled.get("values", [])
    if (axis["unit"] == compiled.get("unit") and len(actual) > 1 and len(actual) == len(expected)
            and np.allclose(actual, expected, atol=1e-8, rtol=0)):
        return compiled["name"]
    return None


def _shape_candidate(axis, x, batch):
    """Flag a well-sampled oscillation for review without assigning its physical origin."""
    unit = axis.get("unit")
    if unit not in TIME_SECONDS and unit not in ANGLE_RADIANS:
        return None
    if len(x) < 12 or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in x) or len(set(x)) != len(x):
        return None
    rows = [row for row in batch["collective"] if row["metric"] in {"bright_1", "survival"}]
    rows.extend(row for row in batch["collective"] if row["metric"] == "states" and row.get("readout") == 1)
    for row in rows:
        values = (row["value"] if row["metric"] != "states" else [p[0] for p in row["probability"]])
        axis_x, y, n = map(np.asarray, (x, [np.nan if p is None else p for p in values], row["shots"]))
        valid = np.isfinite(axis_x) & np.isfinite(y) & (n > 0)
        if np.count_nonzero(valid) < 12:
            continue
        axis_x, y, n = axis_x[valid], y[valid], n[valid]
        fit = adaptive_fit(axis_x, y, n, "shape", unit, probability=True)
        if not fit or fit["aicc_gain"] < 16:
            continue
        period = fit["parameters"]["period"]
        ordered = np.sort(axis_x)
        if np.ptp(ordered) / period < 1.5 or np.max(np.diff(ordered)) > .35 * period:
            continue
        posterior = (y * n + .5) / (n + 1)
        weight = (n + 1) / (posterior * (1 - posterior))
        t = (axis_x - ordered[0]) / np.ptp(ordered)
        design = np.column_stack((np.ones(len(y)), t, t*t))
        trend = np.linalg.lstsq(design * np.sqrt(weight)[:, None], y * np.sqrt(weight), rcond=None)[0]
        trend_rms = np.sqrt(np.average((y - design @ trend)**2, weights=weight))
        if fit["residual_rms"] > .65 * trend_rms or fit["residual_rms"] > .22 * fit["parameters"]["peak_to_peak"]:
            continue
        return {"period": period, "unit": unit, "label": row["label"],
                "observable": row["states"][0] if row["metric"] == "states" else row["metric"]}
    return None


def derive_scan_analysis(report, *, coverage=None, previous=()):
    """Select observables without using a lossy survival proxy for parity."""
    result = []
    stages = {str(stage).strip().upper() for stage in report.get("plan", {}).get("stages", [])}
    destructive_projection = (report.get("readout") == "destructive"
                              and "BLOW_AWAY" in stages and "DETECT_3" in stages)
    rydberg_projection = (report.get("readout") == "destructive" and "DETECT_3" in stages
                          and "RYDBERG_RAMSEY" in stages)
    old = {(item["batch"], item["protocol"], item["observable"], item["label"], item["readout"]): item
           for item in previous}
    for batch in report.get("batches", ()):
        axes = batch["axes"]
        observed = sum(count > 0 for count in batch.get("trial_counts", []))
        entry = {"batch": batch["id"], "axes": [axis["name"] for axis in axes],
                 "points": len(batch["points"]), "observed": observed}
        if len(axes) != 1:
            if coverage is not None:
                state = "multidimensional" if len(axes) > 1 else "no_scan"
                if not axes and report.get("kind") == "statistics" and report.get("plan", {}).get("axes"):
                    state = "missing_axis"
                coverage.append(entry | {"state": state})
            continue
        axis = axes[0]
        x = [point[0] for point in batch["points"]]
        axis_alias = _matching_plan_axis(report, axis)
        protocol = ("frequency_scan" if str(axis.get("unit", "")).lower() in FREQUENCY_UNITS
                    else analysis_protocol(report, axis_alias or axis["name"]))
        if protocol is None:
            if coverage is not None:
                try:
                    candidate = _shape_candidate(axis, x, batch)
                    coverage.append(entry | {"state": "review_shape" if candidate else "unknown_protocol",
                                             "axis_unit": axis.get("unit"), "candidate": candidate})
                except (ValueError, KeyError, TypeError, IndexError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
                    coverage.append(entry | {"state": "fit_error", "axis_unit": axis.get("unit"),
                                             "reasons": {f"形状检查异常 · {type(error).__name__} · {error}": 1}})
            continue
        pairs = [row for row in batch["collective"] if row["metric"] == "states"]
        if protocol == "frequency_scan":
            series = [(row, "survival", row["value"]) for row in batch["collective"] if row["metric"] == "survival"]
        elif protocol == "parity":
            series = [(row, "parity", row["parity"]) for row in pairs if len(row["states"]) >= 4]
        elif protocol in {"rabi", "drive_duration"} and pairs and report.get("readout") == "destructive":
            # Keep one- and two-atom populations separate. Their drive response can differ.
            series = [(row, row["states"][0], [p[0] for p in row["probability"]])
                      for row in sorted(pairs, key=lambda row: len(row["states"]))]
            series.extend((row, "survival", row["value"]) for row in batch["collective"] if row["metric"] == "survival")
        else:
            bright = [row for row in batch["collective"] if row["metric"].startswith("bright_")]
            series = [(row, row["metric"], row["value"]) for row in bright]
            if not series:
                series = [(row, row["states"][0], [p[0] for p in row["probability"]]) for row in pairs]
            if not series and (protocol in {"rabi", "drive_duration"}
                               or destructive_projection and protocol in {"ramsey", "echo"}
                               or rydberg_projection and protocol == "ramsey"):
                series = [(row, "survival", row["value"]) for row in batch["collective"] if row["metric"] == "survival"]
        fitted = 0
        errors = 0
        failures = Counter()
        for row, observable, values in series:
            archived = old.get((batch["id"], protocol, observable, row["label"], row.get("readout")))
            if archived is not None and archived["axis"] == axis:
                result.append(archived)
                fitted += int(bool(archived["fit"]))
                if not archived["fit"]:
                    failures[archived["notes"][-1]] += 1
                continue
            notes = []
            rejected = []
            try:
                if protocol == "frequency_scan":
                    fit = fit_dips(x, row["counts"], row["shots"], axis["unit"], reject=rejected.append)
                else:
                    fit = adaptive_fit(x, values, row["shots"], protocol, axis.get("unit"),
                                       probability=observable != "parity", reject=rejected.append,
                                       width=(len(row["states"][0]) if "states" in row else 0))
            except (ValueError, KeyError, TypeError, IndexError, RuntimeError, ArithmeticError, np.linalg.LinAlgError) as error:
                fit = None
                errors += 1
                rejected.append(f"拟合执行异常 · {type(error).__name__} · {error}")
            if observable == "survival" and protocol in {"ramsey", "echo"}:
                notes.append("拟合量是态选择吹除后测得的条件存活率。频率为该序列的条纹频率。"
                             if destructive_projection else
                             "Rydberg Ramsey 使用末端探测的条件存活率。频率为损失响应的条纹频率。")
            elif protocol in {"rabi", "ramsey", "echo"} and observable in {"00","000","0000","survival"}:
                notes.append("拟合的是归档位串布居或损失响应。物理态含义须按读出定义核对。")
            if protocol == "rabi":
                notes.append("半周期是标定候选。作为 π 脉冲使用需核对共振、初始态和通道标定。")
                if fit and fit["weak_envelope"]:
                    notes.append("衰减包络仅作粗估，振荡周期可独立用于比较。")
            if axis_alias:
                notes.append(f"存档轴 {axis['name']} 的点位和单位与编译轴 {axis_alias} 一致。")
            if protocol in {"ramsey","echo"}:
                notes.append("比较无衰减、指数及高斯包络，衰减时间可由数据约束时才报告。")
                if fit and not any(key in fit["parameters"] for key in ("T2_star", "T2_echo")):
                    notes.append("该扫描范围内未可靠分辨衰减包络。")
                elif fit and fit["weak_envelope"]:
                    notes.append("估计的衰减时间远大于扫描跨度，或其区间较宽，仅作模型估计。定标需延长扫描。")
                if fit and fit["model"] in {"exponential", "gaussian"}:
                    scores = [m["score"] for m in fit["models"]
                              if m["model"] in {"exponential", "gaussian"} and not m["limit"]]
                    if len(scores) == 2 and abs(scores[0] - scores[1]) < 3:
                        notes.append("指数和高斯包络评分接近，当前数据难以区分包络形状。")
            if protocol == "frequency_scan":
                notes.append("使用该批次保存的频率点表，比较单谷与双谷的洛伦兹和高斯模型。中心以横轴设定值为准。")
                if fit and fit["count"] == 2:
                    notes.append("谷的间距来自同一双谷模型，近似区间基于拟合协方差。")
            if protocol == "phase_control":
                notes.append("扫描变量控制两次旋转之间的相位脉冲时长。需匹配无门对照才能提取门相位。")
            if protocol == "drive_duration":
                notes.append("扫描轴绑定到多脉冲序列中的驱动时长。周期描述该读出对扫描轴的响应。")
            if protocol == "parity":
                notes.append("奇偶性来自同期联合计数。单独的振幅不能确定 Bell 或 GHZ 保真度。")
                if axis.get("unit") not in ANGLE_RADIANS:
                    notes.append("横轴为原始控制量，报告该轴周期。角度和 N 倍谐波需要相位标定。")
            if fit is None:
                reason = rejected[0] if rejected else "当前数据不足以识别所需模型。"
                notes.append(reason)
                failures[reason] += 1
            fitted += int(fit is not None)
            result.append({"batch": batch["id"], "protocol": protocol, "observable": observable,
                           "label": row["label"], "metric": row["metric"], "readout": row.get("readout"),
                           "axis": axis, "axis_alias": axis_alias, "fit": fit, "notes": notes})
        if coverage is not None:
            state = "fitted" if fitted else "insufficient_fit" if series else "missing_observable"
            if fitted and fitted < len(series):
                state = "partial_fit"
            if errors:
                state = "fit_error"
            coverage.append(entry | {"state": state, "protocol": protocol, "axis_unit": axis.get("unit"),
                                     "attempted": len(series), "fitted": fitted, "reasons": dict(failures)})
    return result


def analyze_scans(report, *, previous=()):
    coverage = []
    report["adaptive"] = derive_scan_analysis(report, coverage=coverage, previous=previous)
    report["fit_coverage"] = coverage
    report["fit_revision"] = FIT_REVISION


def upgrade_archive(catalog, earliest="", emit=lambda _message: None, *, run_prefix="", destructive_only=False):
    """Attach new derived analysis as a new view of the same measured counts."""
    counts = Counter()
    with catalog.connect() as connection:
        ids = [row[0] for row in connection.execute("""
            SELECT r.id FROM runs r JOIN revisions v
            ON r.id=v.id AND v.version=(SELECT MAX(version) FROM revisions WHERE id=r.id)
            WHERE r.day>=? AND json_array_length(v.report,'$.batches')>0
            AND EXISTS (SELECT 1 FROM json_each(v.report,'$.batches') b
                        WHERE json_array_length(b.value,'$.axes')=1)
            AND (?='' OR substr(r.name,1,length(?))=?)
            AND (?=0 OR json_extract(v.report,'$.readout')='destructive')
            AND COALESCE(json_extract(v.report,'$.fit_revision'),0)<?
            AND (COALESCE(json_extract(v.report,'$.fit_revision'),0)<?
                OR EXISTS (SELECT 1 FROM json_each(v.report,'$.batches') b
                    WHERE json_array_length(b.value,'$.axes')=1
                    AND json_array_length(b.value,'$.points')>=?))
            ORDER BY r.day DESC, r.started DESC
        """, (earliest, run_prefix, run_prefix, run_prefix, destructive_only,
              FIT_REVISION, COVERAGE_BASE_REVISION, EXTENDED_SEARCH_MIN_POINTS))]
    from arm_daily.analysis import snapshot_plan

    for ident in ids:
        data = catalog.detail(ident, include_snapshot=True)
        report = data["report"]
        if report.get("fit_revision", 0) >= FIT_REVISION:
            continue
        if data["snapshot"]:
            report["plan"] = snapshot_plan(data["snapshot"])
        long_scans = {batch["id"] for batch in report["batches"] if len(batch["points"]) >= EXTENDED_SEARCH_MIN_POINTS}
        previous = [item for item in report.get("adaptive", [])
                    if item["batch"] not in long_scans or item["protocol"] == "frequency_scan"
                    ] if report.get("fit_revision", 0) >= COVERAGE_BASE_REVISION else []
        analyze_scans(report, previous=previous)
        derived = report["adaptive"]
        if destructive_only:
            if not any(item["observable"] == "survival" and item["protocol"] in {"ramsey","echo"}
                       for item in derived):
                continue
        report.pop("confirmation", None)
        # An old summary-only recipe or unweighted curve cannot supersede the refit.
        report.pop("inference", None)
        if catalog.save(data, data["fingerprint"], report, data["snapshot"], note="自动补算 · 拟合与覆盖核对",
                        expected_version=data["version"]) is None:
            counts["changed_during_reanalysis"] += 1
            continue
        counts["updated"] += 1
        for item in derived:
            counts[item["protocol"]] += 1
            counts["fitted" if item["fit"] else "unresolved"] += 1
        if counts["updated"] % 20 == 0:
            emit(f"自适应分析 · 已更新 {counts['updated']} 条实验")
    return dict(counts)
