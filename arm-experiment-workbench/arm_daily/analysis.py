"""Project saved FPGA statistics onto their actual points and readout windows."""

from collections import defaultdict
import math

import numpy as np

from fpga_sequence import Repeat, read_schedule, snapshot_project
from fpga_timing import timing_stage_positions
from fpga_workbench import short_name
from fpga_workbench_analysis import _group_counts, _rates, _threshold, fit_series


def snapshot_plan(snapshot):
    project = snapshot_project(snapshot)
    scan = snapshot.get("scan", {})
    points = scan.get("points", []) if scan.get("enabled") else []
    variables = project.get("shared_variables", {})
    axes = []
    for key in dict.fromkeys(key for point in points for key in point.get("values", {})):
        name = short_name(key)
        spec = variables.get(name, {})
        values = list(dict.fromkeys(row["values"][key] for row in points if key in row.get("values", {})))
        diffs = np.diff(sorted(values))
        step = float(diffs[0]) if len(diffs) and np.allclose(diffs, diffs[0]) else None
        bindings = [{"stage": stage.get("name"), "field": field}
                    for stage in project.get("stages", []) if stage.get("enabled", True)
                    for field, variable in stage.get("shared_bindings", {}).items()
                    if variable == name]
        axes.append({"target": key, "name": name, "unit": "ns" if spec.get("value_type") == "time"
                     else spec.get("unit"), "values": values, "step": step, "bindings": bindings})
    fixed = {name: value.get("value") for name, value in variables.items()
             if isinstance(value, dict) and "value" in value and name not in {axis["name"] for axis in axes}}
    return {"axes": axes, "points": points, "order": scan.get("order"), "fixed": fixed,
            "scan_enabled": bool(scan.get("enabled")), "stages": [item.get("name") for item in project.get("stages", [])
                                                                 if item.get("enabled", True)]}


def programmed_timing(snapshot, point=0):
    def pack(parts, prefix=""):
        result = []
        for index, part in enumerate(parts, 1):
            key = f"{prefix}{index}"
            if isinstance(part, Repeat):
                result.append({"id": key, "kind": "repeat", "name": part.name, "count": part.count,
                               "duration": part.duration, "parts": pack(part.parts, key + ".")})
            else:
                result.append({"id": key, "kind": "stage", "name": part.name, "duration": part.duration,
                               "trigger": any(pulse.channel == "BZ_trigger" for pulse in part.pulses)})
        return result

    schedule = read_schedule(snapshot, point)
    return {"duration": schedule.duration, "values": dict(schedule.scan_values), "parts": pack(schedule.parts),
            "stage_positions": timing_stage_positions(schedule.parts)}


def pooled(counts):
    totals = np.asarray(counts, dtype=np.int64).sum(axis=1)
    if np.any(totals < 0):
        raise ValueError("计数不能为负数。")
    shots = totals.sum(axis=-1)
    return {"counts": totals.tolist(), "shots": shots.tolist(),
            "probability": [(row / size).tolist() if size else [None] * len(row) for row, size in zip(totals, shots)]}


def rate_record(num, den):
    value, error = [], []
    for n, d in zip(num, den, strict=True):
        if not 0 <= n <= d:
            raise ValueError("计数超出适用的分母。")
        if d:
            p = int(n) / int(d)
            value.append(p)
            error.append(math.sqrt(p * (1 - p) / int(d)))
        else:
            value.append(None)
            error.append(None)
    return {"counts": [int(n) for n in num], "shots": [int(n) for n in den], "value": value, "stderr": error}


def states_record(joint, width):
    source = pooled(np.asarray(joint)[:, None, :])
    states = [f"{i:0{width}b}" for i in range(2**width)]
    source["states"] = states
    source["parity"] = [sum(p * (-1)**i.bit_count() for i, p in enumerate(row)) if row[0] is not None else None
                        for row in source["probability"]]
    source["ends"] = [row[0] + row[-1] if row[0] is not None else None for row in source["probability"]]
    source["parity_stderr"] = [math.sqrt(max(0, 1 - p*p) / n) if n and p is not None else None
                               for p, n in zip(source["parity"], source["shots"], strict=True)]
    return source


def batch_results(run, batch, selected, groups):
    computed = {"id": batch.id, "source": batch.summary()["source"], "axes": batch.grid.axes(),
                "points": batch.grid.planned, "trial_counts": batch.grid.sum_cells(
                    batch.point_index, np.ones(len(batch.point_index), dtype=int)).tolist(),
                "collective": [], "groups": [], "channels": [], "warnings": []}
    rates = defaultdict(list)
    joint_groups = defaultdict(list)
    bounds = (KeyError, ValueError, IndexError, TypeError, OSError)
    channel_entries = {ch: {"label": f"{ch:02}", "members": [ch], "metrics": {}}
                       for ch in selected if ch in run.channel_ids}
    for ch, entry in channel_entries.items():
        for name in ("loading", "survival"):
            try:
                num, den, _ = _rates(run, batch, [ch], None, name)
                entry["metrics"][name] = rate_record(num, den)
                if any(den):
                    rates[name].append((ch, num, den))
            except bounds as error:
                computed["warnings"].append(f"通道 {ch:02} · {name} · {error}")
    windows = int(run.parse.get("internal_readouts", 0))
    bright = None
    if windows and run.bright is not None and all(run.has_array(name) for name in ("bright_num", "bright_den")):
        bright = [batch.array_on_grid(run.array(name)) for name in ("bright_num", "bright_den")]
    for readout in range(windows):
        if bright is not None:
            for ch, entry in channel_entries.items():
                column = run.channel_ids.index(ch)
                try:
                    num, den = [matrix[:, readout, column] for matrix in bright]
                    entry["metrics"][f"bright_{readout+1}"] = rate_record(num, den)
                    if den.any():
                        rates[f"bright_{readout+1}"].append((ch, num, den))
                except bounds as error:
                    computed["warnings"].append(f"通道 {ch:02} · 读出 {readout+1} · {error}")
        for label, members in groups.items():
            try:
                joint, _ = _group_counts(run, batch, members, label, readout)
                if joint.shape[-1] != 2**len(members):
                    raise ValueError("位串数与组大小不对应。")
                if joint.any():
                    computed["groups"].append({"label": label, "members": list(members), "readout": readout + 1,
                                               "metric": "states", **states_record(joint, len(members))})
                    joint_groups[(len(members), readout + 1)].append((label, joint))
            except bounds as error:
                computed["warnings"].append(f"{label} · 读出 {readout+1} · {error}")
    for name, items in rates.items():
        computed["collective"].append({"label": name, "metric": name, "members": [ch for ch, _, _ in items],
                                       **rate_record(np.sum([n for _, n, _ in items], axis=0),
                                                     np.sum([d for _, _, d in items], axis=0))})
    for (width, readout), items in joint_groups.items():
        used = [label for label, _ in items]
        members = [ch for label in used for ch in groups[label]]
        if len(set(members)) != len(members):
            computed["warnings"].append(f"读出 {readout} 的 {width} 比特分组共享通道，仅显示各组结果。")
            continue
        total = np.sum([joint for _, joint in items], axis=0)
        computed["collective"].append({"label": f"{width} 比特组汇总", "members": members, "readout": readout,
                                       "groups": used, "metric": "states", **states_record(total, width)})
    computed["channels"] = list(channel_entries.values())
    computed["warnings"] = list(dict.fromkeys(computed["warnings"]))
    return computed


def calculate(run, selected, groups):
    results = [batch_results(run, batch, selected, groups) for batch in run.batches.values()]
    if run.kind == "internal_calibration":
        try:
            return results, _threshold(run, {})
        except (ValueError, OSError, KeyError, IndexError, TypeError) as error:
            return results, {"warning": str(error)}
    return results, None


def apply_analysis(report, interpretation):
    from arm_daily.adaptive import derive_scan_analysis

    report.pop("confirmation", None)
    report["interpretation"] = interpretation
    report.pop("inference", None)
    if "adaptive" not in report and (derived := derive_scan_analysis(report)):
        report["adaptive"] = derived
    if interpretation is None:
        return
    metric, method = interpretation.get("metric"), interpretation.get("method")
    inferences = []
    for batch in report["batches"]:
        candidates = [row for row in batch["collective"] if (
            row["metric"] == metric or row["metric"] == "states" and metric in {"ends", "parity"})]
        if len(candidates) != 1 or not batch["axes"]:
            continue
        record = candidates[0]
        values = record.get(metric, record.get("value", []))
        points = batch["points"]
        valid = [i for i, x in enumerate(values) if x is not None and record["shots"][i] > 0]
        if method == "best_observed" and valid:
            peak = max(values[i] for i in valid)
            best = [i for i in valid if values[i] == peak]
            inferences.append({"batch": batch["id"], "method": method, "metric": metric,
                               "candidates": [{"point": points[i], "value": peak, "n": record["shots"][i]}
                                              for i in best]})
        elif method == "oscillation" and len(batch["axes"]) == 1 and len(valid) >= 7:
            try:
                fit = fit_series([points[i][0] for i in valid], [values[i] for i in valid],
                                 "cosine", batch["axes"][0]["unit"], metric=metric)
            except (ValueError, RuntimeError, ArithmeticError):
                continue
            if all(math.isfinite(value) for value in fit["parameters"].values()):
                inferences.append({"batch": batch["id"], "method": method, "metric": metric, "fit": fit})
    report["inference"] = inferences


def filter_channels(report, excluded):
    report.pop("adaptive", None)
    report["channels"] = [channel for channel in report["channels"] if channel not in excluded]
    report["groups"] = {name: members for name, members in report["groups"].items()
                        if not excluded.intersection(members)}
    report["warnings"].append(
        "复核排除通道 " + "、".join(f"{channel:02}" for channel in sorted(excluded)) +
        "。联合统计仅合并完整保留的已验证分组。")
    for batch in report["batches"]:
        batch["channels"] = [row for row in batch["channels"] if not excluded.intersection(row["members"])]
        batch["groups"] = [row for row in batch["groups"] if not excluded.intersection(row["members"])]
        replaced = []
        for row in batch["collective"]:
            if not excluded.intersection(row["members"]):
                replaced.append(row)
                continue
            metric = row["metric"]
            if metric == "states":
                groups = [g for g in batch["groups"] if g["label"] in row["groups"] and g["readout"] == row["readout"]]
                if groups:
                    counts = np.sum([g["counts"] for g in groups], axis=0)
                    replaced.append(row | states_record(counts, len(groups[0]["members"])) |
                                    {"groups": [g["label"] for g in groups],
                                     "members": [ch for group in groups for ch in group["members"]]})
            else:
                channels = [ch for ch in batch["channels"] if ch["members"][0] in row["members"] and metric in ch["metrics"]]
                if channels:
                    items = [ch["metrics"][metric] for ch in channels]
                    replaced.append(row | rate_record(np.sum([g["counts"] for g in items], axis=0),
                                                      np.sum([g["shots"] for g in items], axis=0)) |
                                    {"members": [ch["members"][0] for ch in channels]})
        batch["collective"] = replaced
