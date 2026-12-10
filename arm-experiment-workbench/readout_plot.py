"""Load saved FPGA histograms and calculate raw and readout-corrected curves."""

from __future__ import annotations

import csv
from dataclasses import dataclass, replace
from datetime import date, datetime
from functools import cache
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
from statistics import fmean
import sys
from contextlib import nullcontext
from zipfile import ZipFile

import numpy as np
from scipy.optimize import least_squares

from fpga_sequence import Repeat, read_schedule
from readout_correction import infer_distribution


INPUT_SUFFIXES = {".csv", ".zip", ".rar"}
REFERENCE_PROFILE = Path(__file__).with_name("readout_reference_20261114.json")
MODELS = {
    "points": "仅散点",
    "line": "点之间连线",
    "linear": "直线拟合",
    "sine": "正弦振荡",
    "cosine": "余弦振荡",
    "damped_sine": "指数衰减 × 正弦",
    "damped": "指数衰减 × 余弦",
    "exponential": "指数弛豫",
    "gaussian": "高斯峰",
    "lorentzian": "洛伦兹峰",
}

FIT_FORMULAS = {
    "linear": "y = C + k u",
    "sine": "y = A sin(2πu/T + φ)",
    "cosine": "y = A cos(2πu/T + φ)",
    "damped_sine": "y = A exp(−u/τ) sin(2πu/T + φ)",
    "damped": "y = A exp(−u/τ) cos(2πu/T + φ)",
    "exponential": "y = C + A exp(−u/τ)",
    "gaussian": "y = C + A exp[−(x − x₀)²/(2σ²)]",
    "lorentzian": "y = C + A / [1 + ((x − x₀)/γ)²]",
}


@dataclass(frozen=True)
class CalibrationMatch:
    record_id: str
    started: datetime
    ended: datetime
    signed_gap_seconds: float


@dataclass(frozen=True)
class DailyCalibrationRun:
    name: str
    record_id: str
    channels: tuple[int, ...]


@dataclass(frozen=True)
class DailyCalibration:
    day: date
    runs: tuple[DailyCalibrationRun, ...]
    reference_archive: str | None = None


@dataclass(frozen=True)
class _Calibration:
    name: str
    record_id: str
    started: datetime
    ended: datetime
    probe: tuple
    channels: dict[int, tuple[float, float, float]]


@dataclass(frozen=True)
class Scan:
    name: str
    axis: str
    channels: tuple[int, ...]
    x: np.ndarray
    observed: np.ndarray
    shots: np.ndarray | None = None
    bright_state: int | None = None
    fidelities: tuple[tuple[float, float], ...] = ()
    calibration_source: str = ""
    mapping_note: str = ""
    calibration_match: CalibrationMatch | None = None
    daily_calibration: DailyCalibration | None = None
    readout_key: tuple[int, str, int] | None = None

    @property
    def states(self):
        return tuple(format(i, f"0{len(self.channels)}b") for i in range(self.observed.shape[1]))


@dataclass(frozen=True)
class Experiment:
    name: str
    scans: tuple[Scan, ...]


@dataclass(frozen=True)
class Curve:
    x: np.ndarray
    y: np.ndarray
    parameters: dict[str, float]
    rmse: float
    tau_at_upper_bound: bool = False
    amplitude_at_upper_bound: bool = False


_CALIBRATION_ARRAYS = {"threshold.npy", "bright_fidelity.npy", "dark_fidelity.npy"}
_SINGLE_CHANNEL_ARRAYS = {"bright_num.npy", "bright_den.npy"}


def _interesting(path):
    return (
        path.name == "analysis.json" and path.parent.name == "processing_results"
        or path.name == "session.json"
        or path.parent.name == "snapshots" and path.suffix == ".json"
        or "_data" in path.parts and (
            path.name == "stage.json"
            or path.parent.name.startswith("02_") and (
                path.name.startswith("metadata_") or re.fullmatch(r"g\d+_counts\.npy", path.name)
                or path.name in _CALIBRATION_ARRAYS or path.name in _SINGLE_CHANNEL_ARRAYS
            )
        )
    )


def _rar_files(stream, interesting=_interesting):
    # A desktop shortcut can start Anaconda without its activation scripts.
    dll = Path(getattr(sys, "_MEIPASS", sys.base_prefix)) / "Library" / "bin" / "archive.dll"
    local_dll = os.name == "nt" and dll.is_file()
    original = os.environ.get("LIBARCHIVE")
    if local_dll and original is None:
        os.environ["LIBARCHIVE"] = str(dll)
    try:
        with os.add_dll_directory(str(dll.parent)) if local_dll else nullcontext():
            from libarchive import stream_reader
    except (ImportError, OSError, TypeError) as error:
        raise ValueError("无法加载 RAR 读取组件 libarchive。") from error
    finally:
        if local_dll and original is None:
            os.environ.pop("LIBARCHIVE", None)

    with stream_reader(stream) as archive:
        for entry in archive:
            path = PurePosixPath(entry.pathname.replace("\\", "/"))
            if entry.isreg and interesting(path):
                yield path, b"".join(entry.get_blocks())


def _archive_files(path, interesting=_interesting):
    return dict(_archive_members(path, interesting))


def _archive_members(path, interesting):
    if path.suffix.lower() == ".rar":
        with path.open("rb") as stream:
            yield from _rar_files(stream, interesting)
        return
    with ZipFile(path) as archive:
        for info in archive.infolist():
            name = PurePosixPath(info.filename.replace("\\", "/"))
            if info.is_dir():
                continue
            if interesting(name):
                yield name, archive.read(info)
            elif name.suffix.lower() == ".rar":
                with archive.open(info) as stream:
                    for member, data in _rar_files(stream, interesting):
                        yield name / member, data


def _metadata(stage, read, keys=None):
    manifest = json.loads(read(stage))
    storage = manifest["storage"]
    if storage["codec"] != "node-table-v1":
        raise ValueError("统计元数据格式无法识别。")
    nodes = [
        json.loads(line)
        for chunk in storage["chunks"]
        for line in read(stage.parent / chunk).splitlines()
        if line.strip()
    ]

    @cache
    def array(name):
        return np.load(io.BytesIO(read(stage.parent / name)), allow_pickle=False)

    @cache
    def decode(index):
        if not 0 <= index < len(nodes):
            raise ValueError("统计元数据索引越界。")
        tag, *value = nodes[index]
        if tag == "V":
            return value[0]
        if tag == "D":
            return {key: decode(child) for key, child in value[0]}
        if tag == "L":
            return [decode(child) for child in value[0]]
        if tag == "LC":
            return [item for child in value[0] for item in decode(child)]
        if tag in ("N", "ND"):
            spec = value[-1]
            start = spec["offset"]
            data = array(spec["path"])[start:start + spec["elements"]].reshape(spec["shape"])
            return data if tag == "N" else dict(zip(value[0], data.tolist(), strict=True))
        raise ValueError(f"无法识别的统计节点 {tag}。")

    # Decode only the fields used for scan mapping and classification.
    if keys is None:
        keys = {"layout", "batch_plan", "parse_config", "statistics_storage", "state_mapping", "groups"}
    return {key: decode(index) for key, index in nodes[storage["root"]][1] if key in keys}


def _capture_times(run, read):
    session = json.loads(read(run / "session.json"))
    # Use the acquisition time rather than the time the statistics were saved.
    start = datetime.fromisoformat(session.get("filename_timestamp_local") or session["first_data_utc"])
    if start.utcoffset() is None:
        raise ValueError("采集开始时间缺少时区。")
    end_value = session.get("ended_utc")
    end = datetime.fromisoformat(end_value) if end_value else None
    if end is not None:
        if end.utcoffset() is None or end < start:
            raise ValueError("采集结束时间无效。")
        end = end.astimezone(start.tzinfo)
    return start, end


def _logged_stages(parts, limit):
    stages = []
    for part in parts:
        if isinstance(part, Repeat):
            inner = _logged_stages(part.parts, limit)
            if len(stages) + len(inner) * part.count > limit:
                raise ValueError("FPGA 读出行数与处理分组不一致。")
            stages.extend(inner * part.count)
        else:
            stages.extend(part for pulse in part.pulses if pulse.channel == "BZ_trigger")
        if len(stages) > limit:
            raise ValueError("FPGA 读出行数与处理分组不一致。")
    return stages


def _probe_signatures(run, segment, parse, read):
    snapshot_id = segment.get("snapshot_id", "")
    if not snapshot_id or not re.fullmatch(r"[0-9a-f]{64}", snapshot_id):
        raise ValueError("缺少可核对的 FPGA 快照。")
    snapshot = json.loads(read(run / "snapshots" / f"{snapshot_id}.json"))
    scan = snapshot.get("scan", {})
    point_count = len(scan["points"]) if scan.get("enabled") else 1
    width = parse["points"]
    presence = set(parse["presence_readouts"])
    if not presence <= set(range(width)):
        raise ValueError("外部读出位置越界。")
    internal = [i for i in range(width) if i not in presence]
    if not internal or len(internal) != parse["internal_readouts"]:
        raise ValueError("无法核对内态读出位置。")
    signatures = [set() for _ in internal]
    for i in range(point_count):
        stages = _logged_stages(read_schedule(snapshot, i).parts, width)
        if len(stages) != width:
            raise ValueError("FPGA 读出行数与处理分组不一致。")
        for pos, seen in zip(internal, signatures, strict=True):
            stage = stages[pos]
            pulses = sorted((p.channel, p.start, p.end, p.period, p.duty, p.active_high, p.initial_high)
                            for p in stage.pulses)
            seen.add((stage.name, stage.duration, tuple(pulses), tuple(sorted(stage.dac_events))))
    # A single correction matrix must apply to all points in the plotted scan.
    resolved = []
    for seen in signatures:
        signature = next(iter(seen)) if len(seen) == 1 else None
        resolved.append(signature if signature is not None and signature[0] == "PROBE" else None)
    return tuple(resolved)


def _read_calibration(run, stage, manifest, read):
    meta = _metadata(stage, read, {"layout", "parse_config", "batch_plan", "channel_ids", "comparison"})
    parse = meta["parse_config"]
    segments = meta["layout"]["segments"]
    if (
        manifest.get("status") != "complete" or parse["mode"] != "calibration"
        or meta["comparison"] != "strictly greater than threshold"
        or len(segments) != 1 or len(segments[0]["points"]) != 1
        or len(meta["batch_plan"]["batches"]) != 1
    ):
        return None
    started, ended = _capture_times(run, read)
    if ended is None:
        return None
    probes = _probe_signatures(run, segments[0], parse, read)
    if None in probes or len(set(probes)) != 1:
        return None
    channels = meta["channel_ids"]
    arrays = [np.load(io.BytesIO(read(stage.parent / name)), allow_pickle=False)
              for name in ("threshold.npy", "bright_fidelity.npy", "dark_fidelity.npy")]
    if any(a.shape != (1, len(channels)) for a in arrays):
        return None
    calibrated = {
        int(ch): (float(threshold), float(bright), float(dark))
        for ch, threshold, bright, dark in zip(channels, *(a[0] for a in arrays), strict=True)
        if np.isfinite(threshold) and 0 <= bright <= 1 and 0 <= dark <= 1
    }
    if not calibrated:
        return None
    return _Calibration(run.name, manifest["id"], started, ended, probes[0], calibrated)


def _nearest_calibration(calibrations, started, probe, channels, thresholds):
    if probe is None or any(str(ch) not in thresholds for ch in channels):
        return None, (), None
    best = None
    for cal in calibrations:
        if cal.probe != probe or not all(
            ch in cal.channels and cal.channels[ch][0] == thresholds[str(ch)] for ch in channels
        ):
            continue
        if started >= cal.ended:
            gap = (started - cal.ended).total_seconds()
        elif started < cal.started:
            gap = (started - cal.started).total_seconds()
        else:
            gap = 0.
        rank = (abs(gap), gap < 0, -cal.started.timestamp(), cal.name)
        if best is None or rank < best[0]:
            best = (rank, cal, gap)
    if best is None:
        return None, (), None
    _, cal, gap = best
    fidelities = tuple(cal.channels[ch][1:] for ch in channels)
    return cal.name, fidelities, CalibrationMatch(cal.record_id, cal.started, cal.ended, gap)


def _daily_mean_calibration(calibrations, started, channels):
    day = started.date()
    # A calibration copied into several subarchives still counts as one run.
    same_day = {
        cal.record_id: cal for cal in calibrations
        if cal.started.astimezone(started.tzinfo).date() == day
    }
    fidelities = []
    for ch in channels:
        values = [cal.channels[ch][1:] for cal in same_day.values() if ch in cal.channels]
        if not values:
            return (), None
        bright, dark = zip(*values)
        fidelities.append((fmean(bright), fmean(dark)))

    runs = []
    for cal in sorted(same_day.values(), key=lambda item: (item.started, item.name, item.record_id)):
        used_channels = tuple(ch for ch in channels if ch in cal.channels)
        if used_channels:
            runs.append(DailyCalibrationRun(cal.name, cal.record_id, used_channels))
    return tuple(fidelities), DailyCalibration(day, tuple(runs))


def _histograms(x, counts):
    if not (np.isfinite(counts).all() and np.all(counts >= 0) and np.all(counts == np.floor(counts))):
        raise ValueError("各位串的计数必须为非负整数。")
    unique, indices = np.unique(x, return_inverse=True)
    totals = np.zeros((len(unique), counts.shape[1]), dtype=np.int64)
    np.add.at(totals, indices, counts.astype(np.int64))
    shots = totals.sum(axis=1)
    valid = shots > 0
    return unique[valid], totals[valid] / shots[valid, None], shots[valid]


def _saved_scans(stage, read, run=None, calibrations=()):
    meta = _metadata(stage, read)
    layout = meta["layout"]
    if meta["statistics_storage"]["indexing"] != "selected-cells-v1" or layout["mapping_format"] != "scan-recipe-v1":
        raise ValueError("统计单元与扫描点的关联格式无法识别。")
    segments = layout["segments"]
    offsets = np.r_[0, np.cumsum([item["trials"] for item in segments])]
    parse = meta["parse_config"]
    mapping = meta.get("state_mapping", "")
    bright_match = re.search(r"bright=([01])\b", mapping)
    bright_state = int(bright_match[1]) if bright_match else None
    source = parse.get("internal_threshold_source") or {}
    calibration = source.get("calibration") or {}
    saved = calibration.get("fidelities", {}) if parse.get("mode") == "repeated" else {}
    embedded = {}
    groups = []
    for group in meta["groups"]:
        channels = tuple(int(ch) for ch in group["channels"])
        if not channels or group.get("first_member") != "MSB":
            continue
        counts = np.load(io.BytesIO(read(stage.parent / f"{group['id']}_counts.npy")), allow_pickle=False)
        if counts.ndim != 3 or counts.shape[0] != meta["statistics_storage"]["cells"] or counts.shape[2] != 2 ** len(channels):
            raise ValueError("位串计数形状与统计元数据不一致。")
        groups.append((group["id"], channels, counts))

    # A group histogram uses joint selection. Keep it for its member channels
    # and use channel-wise counting for the remaining archived channels.
    ordinary = tuple(map(int, parse.get("channel_ids", ())))
    grouped = {ch for _, channels, _ in groups for ch in channels}
    if bright_state is not None and any(ch not in grouped for ch in ordinary):
        try:
            bright, total = (np.load(io.BytesIO(read(stage.parent / key)), allow_pickle=False)
                             for key in ("bright_num.npy", "bright_den.npy"))
        except (KeyError, ValueError, OSError):
            bright = total = None
        if (
            bright is not None and bright.ndim == 3 and bright.shape == total.shape
            and bright.shape[0] == meta["statistics_storage"]["cells"] and bright.shape[2] == len(ordinary)
        ):
            for col, ch in enumerate(ordinary):
                if ch in grouped:
                    continue
                yes = bright[:, :, col]
                no = total[:, :, col] - yes
                if not (np.isfinite(yes).all() and np.isfinite(no).all()
                        and np.all(yes >= 0) and np.all(no >= 0)
                        and np.all(yes == np.floor(yes)) and np.all(no == np.floor(no))):
                    continue
                counts = np.stack((yes, no) if bright_state == 0 else (no, yes), axis=2)
                groups.append((f"ch {ch}", (ch,), counts))

    for group_id, channels, _ in groups:
        pairs = tuple((saved.get(str(ch), {}).get("bright_fidelity"), saved.get(str(ch), {}).get("dark_fidelity"))
                      for ch in channels)
        if all(f is not None and 0 <= f <= 1 for pair in pairs for f in pair):
            embedded[group_id] = pairs

    thresholds = parse.get("internal_thresholds") or {}
    needs_fallback = run is not None and calibrations and bright_state is not None and any(
        group_id not in embedded for group_id, _, _ in groups
    )
    started = None
    if needs_fallback:
        try:
            started, _ = _capture_times(run, read)
        except (KeyError, ValueError, TypeError, OSError):
            pass
    can_match_probe = started is not None and parse.get("mode") == "repeated" and any(
        group_id not in embedded and all(str(ch) in thresholds for ch in channels)
        for group_id, channels, _ in groups
    )

    @cache
    def probe_layout(segment_index):
        if not can_match_probe:
            return ()
        try:
            return _probe_signatures(run, segments[segment_index], parse, read)
        except (KeyError, IndexError, ValueError, TypeError, OSError, ArithmeticError):
            return ()

    @cache
    def daily_for(channels):
        return _daily_mean_calibration(calibrations, started, channels)

    batches = meta["batch_plan"]["batches"]
    scans = []
    notices = []
    for batch in batches:
        index = batch["segment"]
        segment = segments[index]
        segment_axes = segment.get("axes", [])
        points = segment["points"]
        if len(segment_axes) > 1:
            notices.append(f"{batch['id']} 有多个扫描轴，当前界面可绘制一维扫描。")
            continue
        if segment_axes:
            target = segment_axes[0]["target"]
            unit = segment_axes[0].get("unit")
            axis = f"{target} ({unit})" if unit else str(target)
            values = np.asarray([point["values"][target] for point in points], dtype=float)
        elif len(points) == 1:
            axis, values = "Scan point", np.array([1.])
        else:
            notices.append(f"{batch['id']} 缺少扫描轴标签。")
            continue

        start, stop = batch["result_cell_start"], batch["result_cell_stop"]
        first, last = batch["trial_start"], batch["trial_stop"]
        per_point = segment["per_point"]
        if (
            not (0 <= start <= stop <= meta["statistics_storage"]["cells"])
            or not (offsets[index] <= first <= last <= offsets[index + 1])
            or stop - start != last - first or per_point < 1
            or len(points) == 0 or not np.isfinite(values).all()
        ):
            raise ValueError("扫描点与统计数组的批次范围不匹配。")
        x_by_trial = values[((np.arange(first, last) - offsets[index]) // per_point) % len(values)]
        probes = probe_layout(index)
        for group_id, channels, counts in groups:
            saved_pairs = embedded.get(group_id, ())
            for position in range(counts.shape[1]):
                x, observed, shots = _histograms(x_by_trial, counts[start:stop, position, :])
                if not len(x):
                    continue
                readout = "内态读出" if parse.get("mode") == "repeated" else "读出"
                group_label = group_id if group_id.startswith("ch ") else f"{group_id} [{', '.join(map(str, channels))}]"
                label = f"{group_label} · {readout} {position + 1}"
                if len(batches) > 1:
                    label += f" · {batch['id']}"
                fidelities = saved_pairs
                name = (source.get("file_name") or "实验随附标定") if fidelities else ""
                match = None
                daily = None
                if not fidelities and started is not None and len(probes) == counts.shape[1]:
                    name, fidelities, match = _nearest_calibration(
                        calibrations, started, probes[position], channels, thresholds,
                    )
                if not fidelities and started is not None:
                    fidelities, daily = daily_for(channels)
                    if daily is not None:
                        name = f"{daily.day.isoformat()} 当天均值（估算）"
                notes = layout.get("mapping_review", {})
                mapping_note = "扫描点来自保存的手动扫描表" if notes.get("mapping_source") == "manual" else ""
                scans.append(Scan(label, axis, channels, x, observed, shots, bright_state,
                                  fidelities, name or "", mapping_note, match, daily,
                                  (index, batch["id"], position)))
    return scans, notices


def _text(path):
    data = path.read_bytes()
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        return data.decode("gb18030")


def _csv_experiment(path):
    table = list(csv.reader(io.StringIO(_text(path))))
    if len(table) < 2 or len(table[0]) < 3:
        raise ValueError("CSV 首列是扫描值，后面是全部位串列，例如 x,N00,N01,N10,N11。")
    axis, *columns = [cell.strip() for cell in table[0]]
    labels = [re.fullmatch(r"([PN])([01]+)", cell, re.I) for cell in columns]
    bits = len(columns).bit_length() - 1
    expected = {format(i, f"0{bits}b") for i in range(2 ** bits)}
    if (
        any(label is None for label in labels)
        or len(columns) != 2 ** bits
        or {label[2] for label in labels} != expected
        or len({label[1].upper() for label in labels}) != 1
    ):
        raise ValueError("CSV 位串列须完整，使用 N00… 表示计数，或 P00… 表示概率。")
    data = np.asarray([[float(cell) for cell in row] for row in table[1:] if row], dtype=float)
    if data.ndim != 2 or data.shape[1] != len(columns) + 1 or not np.isfinite(data).all():
        raise ValueError("CSV 各行需要等长且为有限数字。")
    order = np.argsort([label[2] for label in labels])
    x, values = data[:, 0], data[:, 1:][:, order]
    shots = None
    if labels[0][1].upper() == "N":
        x, values, shots = _histograms(x, values)
    else:
        if np.any(values < 0) or not np.allclose(values.sum(axis=1), 1, rtol=0, atol=1e-7):
            raise ValueError("CSV 每行的概率须非负、总和为 1。")
        if len(np.unique(x)) != len(x):
            raise ValueError("概率 CSV 每个扫描值只能出现一次，合并重复测量可导入计数 CSV。")
        order = np.argsort(x)
        x, values = x[order], values[order]
        values /= values.sum(axis=1, keepdims=True)
    if not len(x):
        raise ValueError("CSV 没有可绘制的有效样本。")
    return Experiment(path.stem, (Scan("CSV 位串分布", axis, tuple(range(bits)), x, values, shots),))


def load_source(path, *, prefer_reference=False):
    """Return usable experiments and per-run import notices."""
    path = Path(path)
    if path.suffix.lower() == ".csv" and path.is_file():
        return [_csv_experiment(path)], []

    if path.is_dir():
        path = path.resolve()
        single_run = (path / "processing_results" / "analysis.json").is_file()
        root = path.parent if single_run else path
        manifests = {PurePosixPath(p.relative_to(root).as_posix()) for p in path.rglob("analysis.json")}
        candidates = manifests
        if single_run:
            candidates = {
                PurePosixPath(p.relative_to(root).as_posix())
                for p in root.glob("*/processing_results/analysis.json")
            } | manifests

        def read(name):
            actual = (root / name).resolve()
            if not actual.is_relative_to(root):
                raise ValueError("统计数据指向了当前目录之外。")
            return actual.read_bytes()
    elif path.suffix.lower() in {".zip", ".rar"}:
        files = _archive_files(path)
        manifests = set(files)
        candidates = manifests
        read = files.__getitem__
    else:
        raise ValueError("请选择 CSV、ZIP、RAR 或实验文件夹。")

    experiments, notices, calibrations, statistical_runs = [], [], [], []
    for manifest in sorted(candidates):
        if manifest.name != "analysis.json" or manifest.parent.name != "processing_results":
            continue
        run = manifest.parent.parent
        name = run.name or path.name
        try:
            stages = json.loads(read(manifest))
            stage = stages["current"].get("2")
            if not stage:
                continue
            stage_path = manifest.parent / stage
            record = json.loads(read(stage_path))
            if record.get("result_type") == "internal_calibration":
                candidate = _read_calibration(run, stage_path, record, read)
                if candidate is not None:
                    calibrations.append(candidate)
            elif record.get("result_type") == "statistics" and manifest in manifests:
                statistical_runs.append((name, run, stage_path))
        except (KeyError, IndexError, ValueError, TypeError, OSError, ArithmeticError) as error:
            notices.append(f"{name} · {error}")

    try:
        reference = json.loads(REFERENCE_PROFILE.read_text(encoding="utf-8")) if statistical_runs else None
    except (OSError, ValueError):
        reference = None
        notices.append("无法读取内置的 11/14 读出标定。")

    @cache
    def reference_for(channels):
        if reference is None:
            return (), None
        values = reference["fidelities"]
        if not all(str(ch) in values for ch in channels):
            return (), None
        pairs = tuple((values[str(ch)]["bright"], values[str(ch)]["dark"]) for ch in channels)
        runs = []
        for record in reference["runs"]:
            used = tuple(ch for ch in channels if ch in record["channels"])
            if used:
                runs.append(DailyCalibrationRun(record["name"], record["record_id"], used))
        return pairs, DailyCalibration(date.fromisoformat(reference["date"]), tuple(runs), reference["archive"])

    for name, run, stage_path in statistical_runs:
        try:
            scans, warnings = _saved_scans(stage_path, read, run, calibrations)
            notices.extend(f"{name} · {message}" for message in warnings)
            if not scans:
                if not warnings:
                    notices.append(f"{name} · 没有可用于校正的有效计数。")
                continue
            for index, scan in enumerate(scans):
                if scan.bright_state is None or (scan.fidelities and not prefer_reference):
                    continue
                pairs, daily = reference_for(scan.channels)
                if daily is not None:
                    scans[index] = replace(scan, fidelities=pairs,
                                           calibration_source=f"{daily.day.isoformat()} 参考均值（估算）",
                                           calibration_match=None, daily_calibration=daily)
            experiments.append(Experiment(name, tuple(scans)))
        except (KeyError, IndexError, ValueError, TypeError, OSError) as error:
            notices.append(f"{name} · {error}")
    return experiments, notices


def site_matrix(fidelities, bright_state):
    """Build a matrix in ascending bitstring order, first channel as MSB."""
    values = np.asarray(fidelities, dtype=float)
    if values.ndim != 2 or values.shape[1] != 2 or not values.size:
        raise ValueError("每个通道需要一对亮态与暗态保真度。")
    if bright_state not in (0, 1) or not np.isfinite(values).all() or np.any((values < 0) | (values > 1)):
        raise ValueError("请选择亮态编码，保真度需在 0 到 1 之间。")
    matrix = np.ones((1, 1))
    for bright, dark in values:
        fidelity_zero, fidelity_one = (bright, dark) if bright_state == 0 else (dark, bright)
        single = np.array([[fidelity_zero, 1 - fidelity_one], [1 - fidelity_zero, fidelity_one]])
        matrix = np.kron(matrix, single)
    return matrix


def load_matrix(path):
    path = Path(path)
    if path.suffix.lower() == ".npy":
        return np.load(path, allow_pickle=False)
    if path.suffix.lower() == ".json":
        return np.asarray(json.loads(_text(path)), dtype=float)
    return np.loadtxt(io.StringIO(_text(path)), delimiter=",", ndmin=2)


def corrected_scan(scan, matrix):
    states = scan.observed.shape[1]
    if matrix.shape != (states, states):
        raise ValueError(f"这组数据需要 {states} × {states} 的读出矩阵。")
    fits = [infer_distribution(matrix, row) for row in scan.observed]
    return np.stack([fit.probabilities for fit in fits]), max(fit.optimality_gap for fit in fits)


def observable(scan, distribution, metric):
    if metric == "parity":
        weights = [(-1) ** state.count("1") for state in scan.states]
        return distribution @ weights
    if metric == "ends":
        return distribution[:, 0] + distribution[:, -1]
    return distribution[:, scan.states.index(metric)]


def channel_probability(scan, distribution, channel):
    """Marginal probability of the bright state in the archive's bit order."""
    pos = scan.channels.index(channel)
    bright = 1 if scan.bright_state is None else scan.bright_state
    return distribution[:, [int(state[pos]) == bright for state in scan.states]].sum(axis=1)


def fit_parameter_values(model, fit):
    if fit is None:
        return {}
    p = fit.parameters
    values = {}
    for key, symbol in (("amplitude", "A"), ("frequency", "T"), ("tau", "τ"),
                        ("phase_at_x_min", "φ"), ("center", "x₀"), ("width", "σ" if model == "gaussian" else "γ"),
                        ("slope", "k"), ("offset", "C"), ("offset_at_x_min", "C")):
        if key in p:
            values[symbol] = 1 / p[key] if key == "frequency" else p[key]
    values["RMSE"] = fit.rmse
    return values


def fit_curve(x, y, model, *, amplitude_limit=np.inf):
    """Unweighted fit over the observed range, with deterministic starting points."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    if model in ("points", "line"):
        return None
    if x.ndim != 1 or y.shape != x.shape or np.any(np.diff(x) <= 0) or not np.isfinite([x, y]).all():
        raise ValueError("拟合需要有限且互异的扫描点。")
    size = {"linear": 2, "cosine": 3, "sine": 3, "damped": 4, "damped_sine": 4,
            "exponential": 3, "gaussian": 4, "lorentzian": 4}[model]
    if len(x) <= size:
        raise ValueError(f"这个模型至少需要 {size + 1} 个扫描点。")
    origin, span = x[0], x[-1] - x[0]
    t = (x - origin) / span
    grid = np.linspace(0., 1., 500)
    if model == "linear":
        slope, intercept = np.polyfit(t, y, 1)
        params = {"offset_at_x_min": intercept, "slope": slope / span}
        return Curve(origin + span * grid, intercept + slope * grid, params,
                     float(np.sqrt(np.mean((intercept + slope * t - y) ** 2))))
    if np.ptp(y) <= 1e-12:
        raise ValueError("信号基本为常数，无法从这组数据估计该模型的形状参数。")

    amplitude = float(np.ptp(y))
    average = float(y.mean())
    if model in ("cosine", "sine", "damped", "damped_sine"):
        damped = model in ("damped", "damped_sine")
        max_frequency = min(0.5 / np.median(np.diff(t)), 100.)
        frequencies = np.linspace(0.15, max_frequency, max(100, int(max_frequency * 24)))

        def oscillation_seed(frequency):
            phase = 2 * np.pi * frequency * t
            design = np.column_stack((np.cos(phase), np.sin(phase)))
            a, b = np.linalg.lstsq(design, y, rcond=None)[0]
            residual = design @ [a, b] - y
            return float(residual @ residual), [np.hypot(a, b), frequency, np.arctan2(-b, a)]

        scores = [oscillation_seed(f) for f in frequencies]
        indices = [i for i in range(1, len(scores) - 1) if scores[i][0] <= min(scores[i - 1][0], scores[i + 1][0])]
        indices.extend([0, len(scores) - 1])
        seeds = [scores[i][1] for i in sorted(indices, key=lambda i: scores[i][0])[:5]]
        lo, hi = [0, .15, -np.inf], [amplitude_limit, max_frequency, np.inf]
        for seed in seeds:
            seed[0] = min(seed[0], amplitude_limit)
        if damped:
            seeds = [seed + [tau] for seed in seeds for tau in (.35, 1.5)]
            lo, hi = lo + [.01], hi + [100.]

        def function(u, amp, freq, phase, *tau):
            envelope = np.exp(-u / tau[0]) if tau else 1.
            return amp * envelope * np.cos(2 * np.pi * freq * u + phase)

        names = ["amplitude", "frequency", "phase_at_x_min"]
        if damped:
            names.append("tau")
    elif model == "exponential":
        def function(u, offset, amp, tau):
            return offset + amp * np.exp(-u / tau)

        seeds = [[y[-1], y[0] - y[-1], tau] for tau in (.1, .4, 1., 3.)]
        lo, hi = [-np.inf, -np.inf, .01], [np.inf, np.inf, 100.]
        names = ["offset", "amplitude", "tau"]
    else:
        def function(u, offset, amp, center, width):
            z = (u - center) / width
            return offset + amp * (np.exp(-.5 * z ** 2) if model == "gaussian" else 1 / (1 + z ** 2))

        seeds = [[average, sign * amplitude, t[index], width]
                 for sign, index in ((1, y.argmax()), (-1, y.argmin())) for width in (.06, .2, .5)]
        lo, hi = [-np.inf, -np.inf, 0., .001], [np.inf, np.inf, 1., 10.]
        names = ["offset", "amplitude", "center", "width"]

    best = None
    for seed in seeds:
        attempt = least_squares(lambda p: function(t, *p) - y, seed, bounds=(lo, hi), max_nfev=800)
        if attempt.success and (best is None or attempt.cost < best.cost):
            best = attempt
    if best is None:
        raise RuntimeError("拟合未收敛，可切换为散点或连线。")
    parameters = dict(zip(names, map(float, best.x), strict=True))
    if "frequency" in parameters:
        parameters["frequency"] /= span
        phase = parameters["phase_at_x_min"]
        # Both trigonometric forms share the same model with a phase offset.
        if model in ("sine", "damped_sine"):
            phase += np.pi / 2
        parameters["phase_at_x_min"] = float((phase + np.pi) % (2 * np.pi) - np.pi)
    for name in ("tau", "width"):
        if name in parameters:
            parameters[name] *= span
    if "center" in parameters:
        parameters["center"] = origin + span * parameters["center"]
    tau_at_upper_bound = "tau" in names and np.isclose(best.x[-1], hi[-1], rtol=1e-6, atol=0)
    amplitude_at_upper_bound = (
        "frequency" in names and np.isfinite(amplitude_limit)
        and np.isclose(parameters["amplitude"], amplitude_limit, rtol=1e-6, atol=0)
    )
    return Curve(origin + span * grid, function(grid, *best.x), parameters,
                 float(np.sqrt(2 * best.cost / len(x))), bool(tau_at_upper_bound), bool(amplitude_at_upper_bound))
