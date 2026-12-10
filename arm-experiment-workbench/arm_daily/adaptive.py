"""Fit protocol-specific observables from verified readout statistics."""

import math
import re
from collections import Counter

import numpy as np
from scipy.optimize import least_squares


TIME_SECONDS = {"ns": 1e-9, "us": 1e-6, "µs": 1e-6, "μs": 1e-6, "ms": 1e-3, "s": 1.0}
ANGLE_RADIANS = {"deg": math.pi / 180, "°": math.pi / 180, "degree": math.pi / 180, "rad": 1.0}
def analysis_protocol(report, axis_name):
    plan = report.get("plan", {})
    axis = next((item for item in plan.get("axes", ()) if item["name"] == axis_name), {})
    unit = axis.get("unit")
    name = axis_name.lower()
    stages = " ".join(map(str, plan.get("stages", ()))).lower()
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
    if ("rabi" in stages or name in {"t_420", "t_microwave"} and re.search(r"psk_addr|rydberg|mw_pulse", stages)):
        if not re.search(r"circuit|ramsey|phase|cz|echo", stages):
            return "rabi"
    return None


def _aicc(chisq, points, params):
    return chisq + 2 * params + 2 * params * (params + 1) / (points - params - 1)


def adaptive_fit(x, y, shots, protocol, unit, *, probability=False, width=0):
    """Choose among supported envelopes, with a constant-only reference."""
    x, y, shots = map(lambda values: np.asarray(values, dtype=float), (x, y, shots))
    present = np.isfinite(x) & np.isfinite(y) & np.isfinite(shots) & (shots > 0)
    x, y, shots = (array[present] for array in (x, y, shots))
    order = np.argsort(x, kind="stable")
    x, y, shots = (array[order] for array in (x, y, shots))
    if len(x) < 8 or len(np.unique(x)) != len(x):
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
    fmax = min(22.0, .46 / float(np.median(np.diff(t))))
    if fmax <= fmin:
        return None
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
    if protocol in {"ramsey", "echo", "rabi"} and len(x) >= 10:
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
                    upper.append(6.)
                try:
                    result = least_squares(lambda params: (predict(t, params, power, harmonic_frequency) - y) / sigma,
                                           initial, bounds=(lower, upper), max_nfev=320)
                except (ValueError, RuntimeError, ArithmeticError):
                    continue
                if result.success and (best is None or result.cost < best.cost):
                    best = result
            if best is None:
                continue
            if power and not (.10 < best.x[-1] < 2.0):
                continue
            name = "phase_harmonic" if harmonic_frequency is not None else model
            ranked.append((_aicc(2 * best.cost, len(x), len(best.x)), name, power, harmonic_frequency, best))
    if not ranked:
        return None
    ranked.sort(key=lambda item: item[0])
    score, model, power, frequency, chosen = ranked[0]
    if power:
        baseline = next((item for item in ranked if item[1] == "cosine"), None)
        if baseline and baseline[0] - score < 3:
            score, model, power, frequency, chosen = baseline
    params = chosen.x
    free_frequency = frequency is None
    frequency = params[3] if free_frequency else frequency
    if flat - score < 6 or free_frequency and (frequency <= fmin * 1.015 or frequency >= fmax * .985):
        return None
    period = float(span / frequency)
    curve_x = np.linspace(x[0], x[-1], 240)
    curve_y = predict((curve_x - x[0]) / span, params, power, None if free_frequency else frequency)
    if np.any(curve_y < low - .10) or np.any(curve_y > high + .10):
        return None
    raw_residuals = y - predict(t, params, power, None if free_frequency else frequency)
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
    return {"model": model, "x": curve_x.tolist(), "y": curve_y.tolist(), "parameters": parameters,
            "units": units, "phase_origin": float(x[0]), "residual_x": x.tolist(),
            "residuals": raw_residuals.tolist(), "points": len(x), "aicc_gain": float(flat - score),
            "models": [{"model":item[1],"score":float(item[0])} for item in ranked]}


def derive_scan_analysis(report):
    """Select observables without using a lossy survival proxy for parity."""
    result = []
    for batch in report.get("batches", ()):
        axes = batch["axes"]
        if len(axes) != 1:
            continue
        axis = axes[0]
        protocol = analysis_protocol(report, axis["name"])
        if protocol is None:
            continue
        pairs = [row for row in batch["collective"] if row["metric"] == "states"]
        if protocol == "parity":
            series = [(row, "parity", row["parity"]) for row in pairs if len(row["states"]) >= 4]
        else:
            bright = [row for row in batch["collective"] if row["metric"].startswith("bright_")]
            series = [(row, row["metric"], row["value"]) for row in bright]
            if not series:
                series = [(row, row["states"][0], [p[0] for p in row["probability"]]) for row in pairs]
            if not series and protocol == "rabi":
                series = [(row, "survival", row["value"]) for row in batch["collective"] if row["metric"] == "survival"]
        for row, observable, values in series:
            fit = adaptive_fit([point[0] for point in batch["points"]], values, row["shots"], protocol,
                               axis.get("unit"), probability=observable != "parity",
                               width=(len(row["states"][0]) if "states" in row else 0))
            notes = []
            if protocol in {"rabi", "ramsey", "echo"} and observable in {"00","000","0000","survival"}:
                notes.append("拟合的是归档位串布居或损失响应。物理态含义须按读出定义核对。")
            if protocol == "rabi":
                notes.append("半周期是标定候选。作为 π 脉冲使用需核对共振、初始态和通道标定。")
            if protocol in {"ramsey","echo"}:
                notes.append("衰减常数仅在数据支持包络时给出。条纹频率对应本次序列，门相位或失谐需核对参考条件。")
                if fit and not any(key in fit["parameters"] for key in ("T2_star", "T2_echo")):
                    notes.append("该扫描范围内未可靠分辨衰减包络。")
            if protocol == "phase_control":
                notes.append("扫描变量控制 PHASE 阶段的时长。周期和相位描述该控制扫描，需匹配无门对照才能提取门相位。")
            if protocol == "parity":
                notes.append("奇偶性来自同期联合计数。单独的振幅不能确定 Bell 或 GHZ 保真度。")
                if axis.get("unit") not in ANGLE_RADIANS:
                    notes.append("横轴为原始控制量，报告该轴周期。角度和 N 倍谐波需要相位标定。")
            if fit is None:
                notes.append("有效数据不足或振荡未显著优于常量模型，保留实测点。")
            result.append({"batch": batch["id"], "protocol": protocol, "observable": observable,
                           "label": row["label"], "metric": row["metric"], "readout": row.get("readout"),
                           "axis": axis, "fit": fit, "notes": notes})
    return result


def upgrade_archive(catalog, earliest="", emit=lambda _message: None):
    """Attach new derived analysis as a new view of the same measured counts."""
    counts = Counter()
    with catalog.connect() as connection:
        ids = [row[0] for row in connection.execute("""
            SELECT r.id FROM runs r JOIN revisions v
            ON r.id=v.id AND v.version=(SELECT MAX(version) FROM revisions WHERE id=r.id)
            WHERE r.day>=? AND json_array_length(v.report,'$.batches')>0
            AND json_array_length(v.report,'$.plan.axes')>0
            AND json_type(v.report,'$.adaptive') IS NULL
            ORDER BY r.day DESC, r.started DESC
        """, (earliest,))]
    for ident in ids:
        from arm_daily.analysis import snapshot_plan

        data = catalog.detail(ident, include_snapshot=True)
        report = data["report"]
        if data["snapshot"]:
            report["plan"] = snapshot_plan(data["snapshot"])
        derived = derive_scan_analysis(report)
        if not derived:
            continue
        report["adaptive"] = derived
        report.pop("confirmation", None)
        catalog.save(data, data["fingerprint"], report, data["snapshot"], note="自动补算 · 实验专用拟合")
        counts["updated"] += 1
        for item in derived:
            counts[item["protocol"]] += 1
            counts["fitted" if item["fit"] else "unresolved"] += 1
        if counts["updated"] % 20 == 0:
            emit(f"自适应分析 · 已更新 {counts['updated']} 条实验")
    return dict(counts)
