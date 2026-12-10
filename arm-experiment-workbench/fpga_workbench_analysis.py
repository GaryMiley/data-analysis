"""Analyze measured FPGA results without coupling their axes to the GUI."""

from __future__ import annotations

from functools import cache
import json
from zipfile import ZipFile
from csv import writer
from io import StringIO
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from fpga_threshold import fit_histogram, gaussian_curve, photon_histogram
from readout_correction import infer_distribution
from readout_plot import (
    REFERENCE_PROFILE, _daily_mean_calibration, _nearest_calibration, _probe_signatures,
    FIT_FORMULAS, fit_curve, fit_parameter_values, site_matrix,
)


OSCILLATIONS = ("sine", "cosine", "damped_sine", "damped")
RATES = ("loading", "survival")
TIME_TO_MS = {"s": 1000.0, "ms": 1.0, "us": .001, "µs": .001, "μs": .001, "ns": 1e-6, "ps": 1e-9}


def _numbers(values):
    return [float(v) if np.isfinite(v) else None for v in values]


def _optional(run, name, default=None):
    return run.array(name) if run.has_array(name) else default


def select_channels(run, request):
    scope = request.get("scope", "all")
    members = tuple(dict.fromkeys(map(int, request.get("channels", ()))))
    if scope == "all":
        points = request.get("average_channels", request.get("sum_channels", run.target_channels))
        members = tuple(dict.fromkeys(map(int, points)))
    if scope in ("all", "custom", "selected") and (
        not members or any(channel not in run.channel_ids for channel in members)
    ):
        raise ValueError("请选择实验中存在的通道。")
    if scope in ("all", "selected"):
        return [(f"Ch {ch}", (ch,), None) for ch in members]
    if scope == "group":
        ident = request.get("group")
        if ident not in run.groups:
            raise ValueError("请选择归档中保存的原子组。")
        group = run.groups[ident]
        return [(f"{ident} [{', '.join(map(str, group))}]", group, ident)]
    if scope == "custom" and len(members) in (2, 3):
        return [(f"[{', '.join(map(str, members))}]", members, None)]
    raise ValueError("自选原子组需要 2 或 3 个通道。")


@cache
def _reference():
    try:
        return json.loads(REFERENCE_PROFILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _readout_calibration(run, batch, readout, channels, option, custom):
    if option == "off":
        return None, {"label": "已关闭校正"}
    if option == "matrix":
        matrix = np.asarray(custom, dtype=float)
        n = 2 ** len(channels)
        if matrix.shape != (n, n) or not np.isfinite(matrix).all() or np.any(matrix < 0) or not np.allclose(matrix.sum(0), 1):
            raise ValueError(f"请为选中通道提供 {n} × {n} 矩阵。数值必须非负，每列和为 1。")
        return matrix, {"label": "用户导入矩阵"}
    if run.bright is None:
        return None, {"label": "缺少亮态位值，无法自动校正"}
    parse = run.parse
    source = parse.get("internal_threshold_source") or {}
    embedded = (source.get("calibration") or {}).get("fidelities", {}) if parse["mode"] == "repeated" else {}
    selected = [(embedded.get(str(ch), {}).get("bright_fidelity"),
                 embedded.get(str(ch), {}).get("dark_fidelity")) for ch in channels]
    label, info = "", {}
    if selected and all(v is not None and 0 <= v <= 1 for pair in selected for v in pair):
        pairs = selected
        label = source.get("file_name") or "实验随附标定"
    else:
        pairs = ()
    archive = run.archive
    if not pairs and run.started and archive.calibrations and parse["mode"] == "repeated":
        try:
            # Bound the cache to this run. A probe has to match at all points.
            if not hasattr(batch, "probe"):
                batch.probe = _probe_signatures(run.path, batch.segment, parse, archive.read)
            label, pairs, match = _nearest_calibration(
                archive.calibrations, run.started, batch.probe[readout], channels,
                parse.get("internal_thresholds") or {},
            )
            if match:
                info = {"record": match.record_id, "started": match.started.isoformat(),
                        "gap_seconds": match.signed_gap_seconds}
        except (KeyError, IndexError, ValueError, TypeError):
            pass
    if not pairs and run.started:
        pairs, daily = _daily_mean_calibration(archive.calibrations, run.started, channels)
        if pairs:
            label = f"{daily.day.isoformat()} 当天均值（估算）"
            info = {"runs": [item.name for item in daily.runs], "method": "逐通道标定算术平均"}
    if not pairs:
        reference = _reference()
        values = reference.get("fidelities", {})
        if all(str(ch) in values for ch in channels):
            pairs = [(values[str(ch)]["bright"], values[str(ch)]["dark"]) for ch in channels]
            label = f"{reference['date']} 参考均值（估算）"
            info = {"archive": reference["archive"], "runs": [item["name"] for item in reference["runs"]],
                    "method": "逐通道标定算术平均"}
    if not pairs:
        return None, {"label": "无可用标定"}
    return site_matrix(pairs, run.bright), {"label": label, "fidelities": pairs, "bright_bit": run.bright, **info}


def _distributions(counts, matrix, shots):
    present = shots > 0
    observed = np.full(counts.shape, np.nan)
    observed[present] = counts[present] / shots[present, None]
    if matrix is None or not present.any():
        return observed, None
    if np.linalg.matrix_rank(matrix) < matrix.shape[0]:
        raise ValueError("读出矩阵秩不足，无法唯一辨识布居。")
    corrected = np.full_like(observed, np.nan)
    if matrix.shape == (2, 2):
        # The two-state simplex is an interval; its least-squares projection has a closed form.
        p0 = (observed[present, 0] - matrix[0, 1]) / (matrix[0, 0] - matrix[0, 1])
        corrected[present, 0] = np.clip(p0, 0, 1)
        corrected[present, 1] = 1 - corrected[present, 0]
    else:
        unique, index = np.unique(counts[present], axis=0, return_inverse=True)
        solutions = np.stack([infer_distribution(matrix, row / row.sum()).probabilities for row in unique])
        corrected[present] = solutions[index]
    return observed, corrected


def _group_counts(run, batch, channels, group, readout):
    if group:
        return batch.array_on_grid(run.array(f"{group}_counts")[:, readout, :]), False
    if len(channels) == 1:
        if run.bright is None:
            raise ValueError("归档缺少位串编码。")
        i = run.channel_ids.index(channels[0])
        if all(run.has_array(name) for name in ("bright_num", "bright_den")):
            bright, total = [run.array(name)[:, readout, i] for name in ("bright_num", "bright_den")]
            if total[batch.sl].any():
                pair = (bright, total - bright) if run.bright == 0 else (total - bright, bright)
                return batch.array_on_grid(np.column_stack(pair)), False
    policy = run.raw_policy(batch)
    if policy is None:
        raise ValueError("这个批次缺少能核对筛选条件的逐次读出。可选择已保存原子组。")
    return batch.grid.sum_cells(batch.point_index, policy.counts(channels, readout)), True


def _rates(run, batch, channels, group, metric):
    cols = [run.channel_ids.index(ch) for ch in channels]
    loaded = run.array("loading_num")[batch.sl][:, cols]
    if metric == "loading":
        sampling = _optional(run, "sample_num")
        if sampling is None:
            sampling = run.array("experiment_num")
        eligible = sampling[batch.sl][:, cols]
    if len(channels) == 1:
        num = loaded[:, 0] if metric == "loading" else run.array("reloading_num")[batch.sl, cols[0]]
        den = eligible[:, 0] if metric == "loading" else loaded[:, 0]
    else:
        policy = None
        if group:
            both = run.array(f"{group}_loading_num")[batch.sl]
        else:
            policy = run.raw_policy(batch)
            if policy is None or not policy.rate_supported.issuperset(channels):
                raise ValueError("这个批次无法核对自选组的装载筛选。")
            both = loaded.all(axis=1).astype(np.int64)
        if metric == "loading":
            if np.any(eligible > 1):
                raise ValueError("缺少该原子组的逐次装载试验分母。")
            num, den = both, eligible.all(axis=1).astype(np.int64)
        elif group:
            num, den = run.array(f"{group}_reloading_num")[batch.sl], both
        else:
            _, returned = policy.population_masks(cols)
            num, den = both * returned.all(axis=1), both
    if np.any(num > den):
        raise ValueError("归档计数大于分母，无法计算该比例。")
    num = batch.grid.sum_cells(batch.point_index, num)
    den = batch.grid.sum_cells(batch.point_index, den)
    observed = np.divide(num, den, out=np.full(den.shape, np.nan), where=den > 0)
    return num.tolist(), den.tolist(), observed


def _threshold_histogram(x, frequency, prior_cut=None):
    total = frequency.sum()
    probability = frequency / total if total else np.zeros(len(x))
    result = {
        "x": x.tolist(), "counts": frequency.tolist(),
        "plot": {"x": x.tolist(), "probability": probability.tolist(), "bin_width": 1},
    }
    try:
        result.update(fit_histogram(x, frequency, prior_cut))
        plot_x = np.linspace(x[0], x[-1], 401)
        result["plot"].update(
            fit_x=plot_x.tolist(),
            fit_y=[gaussian_curve(plot_x, peak).tolist() for peak in result["gaussians"]],
        )
    except ValueError as error:
        result.update(threshold=None, gaussians=[], fit_error=str(error))
    return result


def _threshold(run, request):
    external = run.external_threshold_rows
    if not external:
        raise ValueError("归档缺少可核对的外部读出第 1、2、末行原始计数。")
    counts, valid = (run.array(name, raw=True) for name in ("counts", "valid"))
    if (counts.ndim != 3 or counts.shape != valid.shape
            or counts.shape[1:] != (external[-1] + 1, len(run.channel_ids))):
        raise ValueError("原始计数的行数或通道数与外部读出位置不匹配。")
    saved = run.array("threshold_matrix", raw=True) if run.has_array("threshold_matrix", raw=True) else None
    if saved is not None and (saved.ndim != 3 or saved.shape[1:] != counts.shape[1:]):
        saved = None
    selected = sorted({ch for _, members, _ in select_channels(run, request) for ch in members})
    rows = []
    for channel in selected:
        column = run.channel_ids.index(channel)
        values = counts[:, external, column]
        usable = (valid[:, external, column] != 0) & np.isfinite(values)
        frequency = photon_histogram(values[usable])
        original = None
        if saved is not None:
            cuts = np.unique(saved[:, external, column])
            if len(cuts) == 1 and np.isfinite(cuts[0]):
                original = float(cuts[0])
        rows.append({**_threshold_histogram(np.arange(len(frequency)), frequency, original),
                     "channel": channel, "archive_threshold": original})
    combined = None
    if request.get("scope", "all") == "all":
        frequency = np.zeros(max(len(row["counts"]) for row in rows), dtype=np.int64)
        for row in rows:
            frequency[:len(row["counts"])] += row["counts"]
        combined = {**_threshold_histogram(np.arange(len(frequency)), frequency), "channels": selected}
    return {"mode": "threshold", "name": run.name, "archive": run.archive.path.name,
            "started": run.started.isoformat() if run.started else None, "histograms": rows, "combined": combined,
            "readout_rows": [row + 1 for row in external], "threshold_method": "labview"}


def fit_series(x, y, model, axis_unit=None, *, metric="parity"):
    if model not in OSCILLATIONS:
        raise ValueError("请选择振荡拟合公式。")
    x, y = np.asarray(x, float), np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y)
    order = np.argsort(x[mask], kind="stable")
    is_probability = metric != "parity"
    baseline = .5 if is_probability else 0.
    amplitude_limit = .5 if is_probability else 1.
    fit = fit_curve(x[mask][order], y[mask][order] - baseline, model, amplitude_limit=amplitude_limit)
    parameters = {name: float(value) for name, value in fit_parameter_values(model, fit).items()}
    factor = TIME_TO_MS.get(axis_unit)
    if factor is not None:
        for name in ("T", "τ"):
            if name in parameters:
                parameters[name] *= factor
    formula = FIT_FORMULAS[model]
    if is_probability:
        formula = formula.replace("y = ", "P = 0.5 + ", 1)
    return {"x": fit.x.tolist(), "y": (fit.y + baseline).tolist(), "model": model,
            "parameters": parameters, "parameter_unit": "ms" if factor is not None else axis_unit,
            "formula": formula, "origin": float(x[mask].min()),
            "amplitude_limit": amplitude_limit, "amplitude_at_upper_bound": fit.amplitude_at_upper_bound,
            "tau_at_upper_bound": fit.tau_at_upper_bound}


def _average_channels(series, channels):
    averages = []
    for state in dict.fromkeys(item.get("state") for item in series):
        rows = [item for item in series if item.get("state") == state]
        if {row["channels"][0] for row in rows} != set(channels):
            raise ValueError("部分实验点位缺少读出。请核对参与平均的点位。")
        reference = rows[0]
        corrected = all(row["corrected"] is not None for row in rows)
        calibration = list(dict.fromkeys(row["calibration"]["label"] for row in rows))
        averages.append({
            **reference, "channels": list(channels), "aggregation": "channel_mean",
            "label": "实验点位平均" + (f" · P({state})" if state is not None else ""),
            "raw": _numbers(np.mean(np.asarray([row["raw"] for row in rows], dtype=float), axis=0)),
            "corrected": _numbers(np.mean(np.asarray([row["corrected"] for row in rows], dtype=float), axis=0))
            if corrected else None,
            "shots": np.sum([row["shots"] for row in rows], axis=0).tolist(),
            "numerator": np.sum([row["numerator"] for row in rows], axis=0).tolist(),
            "calibration": {"label": " / ".join(calibration)},
        })
    return averages


def analyze(run, request):
    mode = request.get("mode", "scan1d")
    if mode == "psk":
        from fpga_psk import analyze_psk

        return analyze_psk(run, request)
    if mode == "threshold":
        return _threshold(run, request)
    if mode not in ("scan1d", "scan2d", "fit", "population", "survival"):
        raise ValueError("请选择分析模式。")
    if not run.batches:
        raise ValueError("没有可关联到扫描点的统计结果。可在时序检查中查看 FPGA 快照。")
    batch = run.batches[request.get("batch") or next(iter(run.batches))]
    grid = batch.grid
    x_index = int(request.get("x", 0))
    if grid.keys and not 0 <= x_index < len(grid.keys):
        raise ValueError("所选横轴不存在。")
    kind = grid.kind
    want_2d = mode == "scan2d" or (mode in ("survival", "population") and request.get("view") == "2d")
    y_index = int(request.get("y", 1))
    if want_2d:
        if not grid.keys or not 0 <= y_index < len(grid.keys) or y_index == x_index:
            raise ValueError("请选择两个不同的结果参数。")
        kind = grid.projection_kind(x_index, y_index)
        if kind == "linked":
            raise ValueError("这两个参数是联动的。请用一维扫描显示成对的参数值。")
    if mode == "fit" and not grid.keys:
        raise ValueError("振荡拟合需要实测的一维扫描轴。")
    if len(grid.keys) > 2:
        raise ValueError("这个批次包含三个或更多结果参数。首版会保留点表和时序预览。")
    x = grid.points[:, x_index] if grid.keys else np.ones(len(grid.points))
    y = grid.points[:, y_index] if want_2d else None
    other = grid.points[:, 1 - x_index] if len(grid.keys) == 2 else None
    selected = np.ones(len(x), dtype=bool)
    if not want_2d and grid.kind in ("grid", "irregular"):
        if request.get("slice") is None:
            raise ValueError("请先固定另一轴的值，再查看一维切片。")
        selected = np.isclose(other, float(request["slice"]), rtol=0, atol=1e-12)
    axes = grid.axes()
    axis = axes[x_index] if axes else {"name": "测量", "unit": None}
    readout = int(request.get("readout", 0))
    metric = request.get("metric", "survival" if mode == "survival" else "parity")
    result = {
        "name": run.name, "archive": run.archive.path.name, "batch": batch.id,
        "readout": readout + 1 if metric not in RATES else None,
        "mode": mode, "metric": metric, "x_axis": axis, "y_axis": axes[y_index] if want_2d else None,
        "other_axis": axes[1 - x_index] if len(axes) == 2 else None,
        "kind": kind, "series": [], "warnings": [], "readout_type": run.parse.get("mode"),
    }
    if run.reconstruction_source:
        result["reconstruction"] = run.reconstruction_source
    correction = request.get("correction", "auto" if mode in ("fit", "population") else "off")
    if metric == "states" and mode == "fit":
        raise ValueError("拟合需要选择单个布居、亮态概率或奇偶性。")
    selection = select_channels(run, request)
    if metric not in RATES and not run.has_state_counts(batch):
        raise ValueError("这个批次没有可用的逐态计数。若保存了装载和回捕数，可选择对应指标分析。")
    if metric in RATES and not run.has_array("loading_num"):
        raise ValueError("这个批次缺少装载计数，无法计算所选比例。")
    if metric == "survival" and not run.has_array("reloading_num"):
        raise ValueError("这个批次缺少回捕计数，无法计算条件存活率。")
    for label, channels, group in selection:
        coord = {"x": x[selected].tolist(), "channels": list(channels),
                 "y": y[selected].tolist() if y is not None else None,
                 "other": other[selected].tolist() if other is not None else None}
        try:
            if metric in RATES:
                num, den, obs = _rates(run, batch, channels, group, metric)
                observed = obs[:, None]
                shots = np.asarray(den)
                corr, cal = None, {"label": "归档装载与回捕计数"}
                numerators = np.asarray(num)[:, None]
                labels = [label]
            else:
                if not 0 <= readout < run.parse.get("internal_readouts", 0):
                    raise ValueError("选中的量子态读出不存在。")
                joint, reconstructed = _group_counts(run, batch, channels, group, readout)
                shots = joint.sum(axis=1)
                try:
                    matrix, cal = _readout_calibration(run, batch, readout, channels, correction, request.get("matrix"))
                except ValueError as error:
                    matrix, cal = None, {"label": "标定无法应用"}
                    result["warnings"].append(f"{label} · {error}")
                try:
                    observed, corr = _distributions(joint, matrix, shots)
                except ValueError as error:
                    observed, corr = _distributions(joint, None, shots)
                    result["warnings"].append(f"{label} · {error}")
                size = joint.shape[1]
                if metric == "states":
                    weights = np.eye(size, dtype=int)
                    labels = [f"{label} · {i:0{len(channels)}b}" for i in range(size)]
                elif metric == "parity":
                    weights = np.array([[(-1) ** i.bit_count()] for i in range(size)])
                    labels = [label]
                elif metric == "ends":
                    weights = np.array([[int(i in (0, size - 1))] for i in range(size)])
                    labels = [label]
                elif metric == "bright" and len(channels) == 1 and run.bright is not None:
                    weights = np.eye(size, dtype=int)[:, [run.bright]]
                    labels = [label]
                elif len(metric) == len(channels) and set(metric) <= {"0", "1"}:
                    weights = np.eye(size, dtype=int)[:, [int(metric, 2)]]
                    labels = [label]
                else:
                    raise ValueError("所选指标与通道组的位串长度不匹配。")
                observed = observed @ weights
                corr = corr @ weights if corr is not None else None
                numerators = joint @ weights
                if reconstructed:
                    cal = {**cal, "selection": "用逐次读出重建，筛选规则已对照归档统计"}
            for index, series_label in enumerate(labels):
                series = {
                    **coord, "label": series_label, "raw": _numbers(observed[selected, index]),
                    "corrected": _numbers(corr[selected, index]) if corr is not None else None,
                    "shots": shots[selected].tolist(),
                    "numerator": numerators[selected, index].tolist(), "calibration": cal,
                }
                if metric == "states":
                    series["state"] = f"{index:0{len(channels)}b}"
                result["series"].append(series)
        except (KeyError, IndexError, ValueError, TypeError) as error:
            result["warnings"].append(f"{label} · {error}")
    if not result["series"]:
        raise ValueError("；".join(result["warnings"][:4]) or "没有可显示的数据。")
    if request.get("scope", "all") == "all":
        result["channel_series"] = result["series"]
        result["series"] = _average_channels(result["series"], [members[0] for _, members, _ in selection])
    if mode == "fit":
        model = request.get("model")
        if model not in OSCILLATIONS:
            model = "damped" if axis.get("unit") in TIME_TO_MS else "cosine"
        for item in [*result["series"], *result.get("channel_series", ())]:
            item["fits"] = {}
            for key in ("raw", "corrected"):
                if (curve := item[key]) is not None:
                    try:
                        item["fits"][key] = fit_series(item["x"], curve, model, axis.get("unit"), metric=metric)
                    except (ValueError, RuntimeError, ArithmeticError) as error:
                        result["warnings"].append(f"{item['label']} · {key} · {error}")
            item["fit"] = item["fits"].get("corrected") or item["fits"].get("raw")
    return result


def _csv_text(result):
    out = StringIO(newline="")
    csv = writer(out)
    if result["mode"] == "psk" and result.get("view") == "measured":
        x, y = result["x_axis"], result["y_axis"]
        csv.writerow(["archive", "experiment", "batch", "measurement", "group", "channels",
                      "x_axis", "x_unit", "x", "y_axis", "y_unit", "y", "numerator", "denominator", "probability"])
        for measurement in ("single", "pair", "sites"):
            for group in result[measurement]:
                for i, y_value in enumerate(result["y_values"]):
                    for j, x_value in enumerate(result["x_values"]):
                        csv.writerow([result["archive"], result["name"], result["batch"], measurement, group["id"],
                                      ",".join(map(str, group["channels"])), x["name"], x["unit"], x_value,
                                      y["name"] if y else None, y["unit"] if y else None, y_value,
                                      group["numerator"][i][j], group["shots"][i][j], group["values"][i][j]])
    elif result["mode"] == "psk":
        csv.writerow(["archive", "experiment", "batch", "measurement", "group", "channels",
                      "1013_MHz", "PSK_deg", "numerator", "denominator", "probability"])
        origin = result["archive"], result["name"], result["batch"]
        for measurement in ("single", "pair"):
            for group in result[measurement]:
                channels = ",".join(map(str, group["channels"]))
                for y, phase in enumerate(result["phases"]):
                    for x, frequency in enumerate(result["frequencies"]):
                        csv.writerow([*origin, measurement, group["id"], channels, frequency, phase,
                                      group["numerator"][y][x], group["shots"][y][x], group["values"][y][x]])
    elif result["mode"] == "threshold":
        csv.writerow(["archive", "experiment", "started", "channel", "readout_rows", "photon_count", "frequency",
                      "threshold", "initial_threshold", "intersection_guess", "archive_threshold",
                      "low_mean", "low_sigma", "high_mean", "high_sigma", "fit_status"])
        histograms = list(result["histograms"])
        if result.get("combined"):
            histograms.append({**result["combined"], "channel": "sum"})
        for hist in histograms:
            low, high = hist["gaussians"] or ({}, {})
            for x, frequency in zip(hist["x"], hist["counts"], strict=True):
                csv.writerow([result["archive"], result["name"], result["started"], hist["channel"],
                              ",".join(map(str, result["readout_rows"])), x, frequency, hist["threshold"],
                              hist.get("initial_threshold"), hist.get("intersection_guess"), hist.get("archive_threshold"),
                              low.get("mean"), low.get("sigma"), high.get("mean"), high.get("sigma"),
                              hist.get("fit_error", "ok")])
    else:
        extra = result["y_axis"] or result["other_axis"]
        name = result["x_axis"]["name"]
        csv.writerow(["archive", "experiment", "batch", "readout", "channels", "series",
                      name, "x_unit", extra["name"] if extra else "other_axis", "other_unit", "metric",
                      "readout_type", "numerator", "denominator", "raw", "corrected", "calibration", "aggregation"])
        for series in result["series"]:
            size = len(series["x"])
            other = series["y"] or series["other"] or [None] * size
            corrected = series["corrected"] or [None] * size
            for index, point in enumerate(series["x"]):
                csv.writerow([result["archive"], result["name"], result["batch"], result["readout"],
                              ",".join(map(str, series["channels"])), series["label"], point, result["x_axis"]["unit"],
                              other[index], extra["unit"] if extra else None, result["metric"], result["readout_type"],
                              series["numerator"][index], series["shots"][index], series["raw"][index],
                              corrected[index], series["calibration"]["label"], series.get("aggregation")])
    return out.getvalue().encode("utf-8-sig")


def export_bundle(path, result, images):
    """Atomically export the same figures the user was viewing plus all result rows."""
    path = Path(path)
    with NamedTemporaryFile(dir=path.parent, suffix=".zip", delete=False) as target:
        pending = Path(target.name)
    try:
        with ZipFile(pending, "w") as bundle:
            bundle.writestr("data.csv", _csv_text(result))
            bundle.writestr("analysis.json", json.dumps(result, ensure_ascii=False, allow_nan=False, indent=2))
            if result["mode"] == "psk":
                working = result.get("working", {})
                drift = result.get("drift", {})
                columns = (
                    "frequency", "mean", "std", "low", "shots", "mean_ci", "std_ci", "eligible",
                    "pair_phase_count", "single_phase_count", "phase", "single_value",
                )
                drift_fields = (
                    "method", "outer_threshold", "inner_threshold", "first_round", "last_round",
                    "elapsed_hours", "center", "phase_center", "mean_p00", "outer_cells", "inner_cells", "warning",
                )
                drift_rows = [{**block, **{key: drift.get(key) for key in drift_fields[:3]}}
                              for block in drift.get("blocks", ())]
                for filename, fields, rows in (
                    ("psk_columns.csv", columns, working.get("columns", ())),
                    ("psk_drift.csv", drift_fields, drift_rows),
                ):
                    if rows:
                        table = StringIO(newline="")
                        csv = writer(table)
                        csv.writerow(("pair_p00_" + field if field in {"mean", "std", "low", "shots",
                                      "mean_ci", "std_ci"} else field) for field in fields)
                        csv.writerows([row.get(field) for field in fields] for row in rows)
                        bundle.writestr(filename, table.getvalue().encode("utf-8-sig"))
            for name, image in images.items():
                bundle.writestr(f"{name}.png", image)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)
