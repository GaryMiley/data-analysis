"""Rebuild readout statistics from a capture log and a matching readout profile."""

from hashlib import sha256
from io import BytesIO
import json
from pathlib import PurePosixPath

import numpy as np

from fpga_sequence import Repeat, read_schedule, snapshot_project


def _readout_windows(parts):
    windows = []
    for part in parts:
        if isinstance(part, Repeat):
            windows.extend(_readout_windows(part.parts) * part.count)
            continue
        triggers = [pulse for pulse in part.pulses if pulse.channel == "BZ_trigger"]
        if triggers:
            if len(triggers) != 1 or triggers[0].period:
                raise ValueError("采集触发在同一步骤中重复，无法自动定位日志行。")
            windows.append(part)
    return windows


def _layout(snapshot):
    windows = _readout_windows(read_schedule(snapshot).parts)
    names = [part.name for part in windows]
    if not (names[:2] == ["DETECT_1", "DETECT_2"] and names[-1:] == ["DETECT_3"]
            and len(names) >= 4 and all(name == "PROBE" for name in names[2:-1])):
        raise ValueError("时序里的采集触发与已知的 DETECT / PROBE 格式不匹配。")

    def signature(part):
        return part.name, part.duration, frozenset(part.pulses), part.dac_events

    if len({signature(part) for part in windows[2:-1]}) != 1:
        raise ValueError("多个 PROBE 窗口的配置不同，无法自动套用统一阈值。")
    return len(windows), tuple(map(signature, [*windows[:3], windows[-1]]))


def _photon_counts(run):
    archive = run.archive
    manifest = run.path / "parts.jsonl"
    if manifest not in archive.members or not archive.read(manifest).strip():
        raise ValueError("未保存原始采集日志，仅可查看 FPGA 时序。")
    payload = bytearray()
    for line in archive.read(manifest).splitlines():
        part = json.loads(line)
        path = PurePosixPath(part["file"])
        if path.is_absolute() or ".." in path.parts or part["offset"] != len(payload):
            raise ValueError("原始日志分片顺序无法核对。")
        member = run.path / path
        if member not in archive.members:
            raise ValueError("归档缺少原始采集日志分片。")
        data = archive.read(member)
        if len(data) != part["bytes"] or sha256(data).hexdigest() != part["sha256"]:
            raise ValueError("原始日志大小或校验值与分片清单不符。")
        payload.extend(data)
    # Load integers strictly. Refuse a malformed row instead of shifting all subsequent windows.
    if payload.startswith((b"COUNT_CHANNELS=24\n", b"COUNT_CHANNELS=24\r\n")):
        payload = bytearray(payload.partition(b"\n")[2])
    if not payload.strip():
        raise ValueError("未保存有效的原始采集行。")
    counts = np.loadtxt(BytesIO(payload), delimiter=",", dtype=np.int64, ndmin=2, comments=None)
    if not counts.size or (counts < 0).any():
        raise ValueError("原始日志没有可用的非负计数。")
    return counts


def _profile(run, donors, signature, columns):
    eligible = [item for item in donors if item.started and run.started and item.started < run.started
                and item.name[:8] == run.name[:8]]
    eligible.sort(key=lambda item: (item.default_snapshot == run.default_snapshot, item.started), reverse=True)
    for item in eligible:
        try:
            donor_width, fingerprint = _layout(item.snapshots[item.default_snapshot])
            source = item.parse
            cols = np.array(source["columns"], dtype=np.intp)
            cuts = np.asarray(item.array("threshold_matrix", raw=True))
            if (fingerprint != signature or source["mode"] != "repeated"
                    or tuple(source["presence_readouts"]) != (0, 1, donor_width - 1)
                    or item.bright != 1 or tuple(source["channel_ids"]) != item.channel_ids
                    or len(cols) != len(item.channel_ids) or len(set(cols)) != len(cols)
                    or min(cols) < 0 or max(cols) >= columns
                    or cuts.ndim != 3 or cuts.shape[1:] != (donor_width, len(cols))
                    or not cuts.size or not np.isfinite(cuts).all() or not np.all(cuts == cuts[0])
                    or not np.all(cuts[0, 2:-1] == cuts[0, 2])):
                continue
            # A different number of repeats can share a profile, but verify the window types.
            return item, cols, cuts[0], donor_width
        except (KeyError, IndexError, TypeError, ValueError):
            continue
    raise ValueError("找不到同日、读出配置匹配且已保存阈值的前序实验。")


def _verified_frames(counts, width):
    if width < 4 or len(counts) < width or len(counts) % width:
        return None
    frames = counts.reshape(-1, width, counts.shape[1])
    totals = frames.sum(axis=2)
    presence, probes = totals[:, [0, 1, -1]], totals[:, 2:-1]
    # The three recapture/existence windows have a different exposure than the internal probe.
    high = np.median(presence, axis=0).min()
    low = np.median(probes, axis=0).max()
    split = (high + low) / 2
    if high >= 2 * max(1, low) and (presence > split).mean() >= .9 and (probes < split).mean() >= .9:
        return frames
    return None


def _verified_scan(run, snapshot, trials):
    event_file = run.path / "experiment_events.jsonl"
    if event_file not in run.archive.members:
        return None
    events = [json.loads(line) for line in run.archive.read(event_file).splitlines()]
    planned = [event for event in events if event.get("kind") == "sequence_planned"]
    accepted = [event for event in events if event.get("kind") == "sequence_accepted"]
    stopped = [event for event in events if event.get("kind") == "sequence_boundary_stop"]
    if (len(planned) != 1 or len(accepted) != 1 or len(stopped) != 1
            or planned[0].get("snapshot_id") != run.default_snapshot
            or stopped[0].get("transaction_id") != accepted[0].get("transaction_id")
            or stopped[0].get("completed_sequences") != trials):
        return None
    scan = snapshot["scan"]
    points = scan.get("points", ())
    if not points or "first active axis changes fastest" not in scan.get("order", ""):
        return None
    # Every scheduled point must keep the same trigger windows.
    first = _readout_windows(read_schedule(snapshot).parts)
    if any(_readout_windows(read_schedule(snapshot, i).parts) != first for i in range(1, len(points))):
        return None
    axes = []
    for target in points[0]["values"]:
        name = target.removeprefix("shared_variables.").removesuffix(".value")
        spec = snapshot_project(snapshot).get("shared_variables", {}).get(name, {})
        axes.append({"target": target, "unit": "ns" if spec.get("value_type") == "time" else spec.get("unit")})
    return {"axes": axes, "points": points} if axes else None


def rebuild_capture(run, donors):
    counts = _photon_counts(run)
    if run.default_snapshot is None:
        raise ValueError("原始日志缺少可匹配的 FPGA 快照。")
    snapshot = run.snapshots[run.default_snapshot]
    width, signature = _layout(snapshot)
    donor, columns, cuts, donor_width = _profile(run, donors, signature, counts.shape[1])
    frames = _verified_frames(counts, width)
    warnings = []
    if frames is None and donor_width > width:
        frames = _verified_frames(counts, donor_width)
        if frames is not None:
            warnings.append(f"日志按每组 {donor_width} 行排列，FPGA 配置是 {width} 行。仅用读取位置可对齐的前置检测、首个 PROBE 和末次检测汇总，扫描点未关联。")
    if frames is None:
        raise ValueError("原始计数的行节奏与采集触发无法对齐。")
    trials = len(frames)
    observed_width = frames.shape[1]
    internal = frames[:, 2:width - 1, columns]
    windows = internal.shape[1]
    load = frames[:, 1, columns] > cuts[1]
    returned = frames[:, -1, columns] > cuts[-1]
    usable = load & returned
    arrays = {name: value.astype(np.uint8) for name, value in {
        "loading_num": load, "sample_num": np.ones(load.shape, dtype=bool),
        "reloading_num": usable, "bright_num": (internal > cuts[2]) & usable[:, None, :],
        "bright_den": np.broadcast_to(usable[:, None, :], internal.shape),
    }.items()}
    scan_enabled = snapshot["scan"].get("enabled", False)
    grid = None
    if scan_enabled and observed_width == width:
        grid = _verified_scan(run, snapshot, trials)
        if grid is None:
            warnings.append(f"日志有 {trials} 组有效采集帧，无法与 FPGA 扫描记录逐点对齐。显示整次统计。")
    segment = {"trials": trials, "per_point": 1, "snapshot_id": run.default_snapshot if grid else None}
    segment.update(grid or {"axes": [], "points": [{"values": {}}]})
    entry = {"id": "raw-log", "segment": 0, "trial_start": 0, "trial_stop": trials,
             "result_cell_start": 0, "result_cell_stop": trials}
    source = {"threshold_run": donor.name, "rows_per_frame": observed_width,
              "fpga_windows": width, "scan_aligned": bool(grid), "warnings": warnings}
    meta = {
        "layout": {"mapping_format": "scan-recipe-v1", "segments": [segment]},
        "statistics_storage": {"indexing": "selected-cells-v1", "cells": trials},
        "state_mapping": "repeated internal bright=1; presence bits are selection only",
        "channel_ids": donor.channel_ids,
        "parse_config": {"mode": "repeated", "internal_readouts": windows, "points": width,
                         "presence_readouts": [0, 1, width - 1],
                         "internal_thresholds": dict(zip(map(str, donor.channel_ids), cuts[2].tolist()))},
    }
    return meta, entry, arrays, source
