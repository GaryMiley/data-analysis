"""Import indexed FPGA acquisition data and inspect measured and compiled scans."""

from __future__ import annotations

import base64
from collections import Counter
from functools import cached_property
from io import BytesIO
import json
from pathlib import Path
import re
from tempfile import TemporaryDirectory

import numpy as np

from fpga_raw_capture import rebuild_capture
from fpga_sequence import Repeat, read_schedule
from fpga_timing import plot_timing
from readout_plot import (
    _archive_members, _capture_times, _interesting, _metadata, _read_calibration,
)

_STATISTICS = {
    "loading_num", "sample_num", "reloading_num", "loading_num_1", "loading_rate",
    "reloading_rate", "experiment_num",
    "reloading_den", "status",
}
_ERRORS = (KeyError, IndexError, ValueError, TypeError, OSError, ArithmeticError)


def _workbench_member(path):
    if (_interesting(path) or path.name in ("experiment_events.jsonl", "parts.jsonl")
            or path.name == "analysis.json" and path.parent.parent.name == "processing_results"
            or path.suffix.lower() == ".log"):
        return True
    if "_data" not in path.parts:
        return False
    if path.parent.name.startswith("01_"):
        return path.name.startswith("metadata_") or path.name in {
            "bits.npy", "valid.npy", "cell_ids.npy", "counts.npy", "threshold_matrix.npy",
        }
    return path.parent.name.startswith("02_") and (
        path.stem in _STATISTICS or re.fullmatch(r"g\d+_(loading|reloading)_num", path.stem)
    )


class Archive:
    def __init__(self, path, *, extra_members=None, allow_empty=False):
        self.path = Path(path)
        self.temp = TemporaryDirectory(prefix="fpga-workbench-")
        self.members = {}
        self.runs = {}
        self.warnings = []
        if not self.path.is_dir() and self.path.suffix.lower() not in {".zip", ".rar"}:
            raise ValueError("请选择实验目录、ZIP 或 RAR 压缩包。")
        def interesting(member):
            return _workbench_member(member) or bool(extra_members and extra_members(member))

        if self.path.is_dir():
            from pathlib import PurePosixPath

            files = ((PurePosixPath(self.path.name) / PurePosixPath(member.relative_to(self.path).as_posix()), member)
                     for member in self.path.rglob("*") if member.is_file() and not member.is_symlink())
            contents = ((path, file.read_bytes()) for path, file in files if interesting(path))
        else:
            contents = _archive_members(self.path, interesting)
        run_paths = set()
        nested = {}
        for index, (member, data) in enumerate(contents):
            if member.is_absolute() or ".." in member.parts or ":" in member.as_posix():
                continue
            if len(data) >= 256_000:
                cached = Path(self.temp.name) / str(index)
                cached.write_bytes(data)
                self.members[member] = cached
            else:
                self.members[member] = data
            if member.name == "analysis.json":
                if member.parent.name == "processing_results":
                    run_paths.add(member.parent.parent)
                elif member.parent.parent.name == "processing_results":
                    parent_run = member.parent.parent.parent
                    run_paths.add(parent_run)
                    nested.setdefault(parent_run, []).append(member)
            elif member.parent.name == "snapshots":
                run_paths.add(member.parent.parent)
            elif member.name in {"session.json", "experiment.json"}:
                run_paths.add(member.parent)
        self.calibrations = []
        for path in sorted(run_paths, key=lambda item: (item.name, str(item))):
            if not re.match(r"20\d{6}[_-]?\d{6}(?!\d)", path.name) and path / "processing_results/analysis.json" not in self.members:
                continue
            run = Run(self, path)
            run.variants = [Run(self, path, manifest=entry) for entry in sorted(nested.get(path, []))]
            self.runs[run.id] = run
            if run.kind == "internal_calibration":
                try:
                    calibration = _read_calibration(path, run.stage, run.record, self.read)
                    if calibration is not None:
                        self.calibrations.append(calibration)
                except _ERRORS as error:
                    self.warnings.append(f"{path.name} · 不能自动匹配标定 · {error}")
        if not self.runs and not allow_empty:
            self.close()
            raise ValueError("压缩包里没有可识别的 FPGA 实验。")
        donors = [run for run in self.runs.values() if run.batches and run.has_array("threshold_matrix", raw=True)]
        for run in self.runs.values():
            if (run.kind == "timing" and not run.batches and not any(v.batches for v in run.variants)
                    and run.path / "parts.jsonl" in self.members):
                run.rebuild_from_log(donors)

    def close(self):
        self.temp.cleanup()

    def read(self, name):
        member = self.members[name]
        return member.read_bytes() if isinstance(member, Path) else member

    def array(self, name):
        member = self.members[name]
        if isinstance(member, Path):
            return np.load(member, allow_pickle=False)
        return np.load(BytesIO(member), allow_pickle=False)

    def find(self, prefix):
        matches = [run for run in self.runs.values() if run.name.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"找不到唯一的实验 {prefix}")
        return matches[0]

    def summary(self):
        return {"name": self.path.name, "warnings": self.warnings,
                "runs": [run.summary() for run in self.runs.values()]}


class ScanGrid:
    def __init__(self, segment):
        self.definitions = tuple(segment.get("axes", ()))
        self.keys = tuple(axis["target"] for axis in self.definitions)
        if len(set(self.keys)) != len(self.keys):
            raise ValueError("结果点表有重复轴名。")
        points = segment.get("points", ())
        if not points or (not self.keys and len(points) != 1):
            raise ValueError("结果缺少可关联的扫描点或参数名。")
        pairs = [tuple(float(point["values"][key]) for key in self.keys) for point in points]
        if not np.isfinite(np.asarray(pairs)).all():
            raise ValueError("结果点表有非有限数值。")
        self.planned = list(dict.fromkeys(pairs))
        lookup = {point: index for index, point in enumerate(self.planned)}
        self.to_grid = np.array([lookup[point] for point in pairs], dtype=np.intp)
        self.points = np.array(self.planned, dtype=float)
        self.values = [np.unique(self.points[:, column]).tolist() for column in range(len(self.keys))]
        self.kind = self.projection_kind(0, 1) if len(self.keys) >= 2 else ("one" if self.keys else "single")

    def projection_kind(self, x, y):
        nx, ny = len(self.values[x]), len(self.values[y])
        pairs = len(set(zip(self.points[:, x], self.points[:, y])))
        if nx > 1 and ny > 1 and pairs == nx * ny:
            return "grid"
        if pairs == nx == ny or min(nx, ny) == 1:
            return "linked"
        return "irregular"

    def axes(self):
        result = []
        for axis, values in zip(self.definitions, self.values, strict=True):
            diffs = np.diff(values)
            regular = diffs.size and np.allclose(diffs, diffs[0])
            result.append({
                "target": axis["target"], "name": short_name(axis["target"]),
                "unit": axis.get("unit") or "unknown", "values": values,
                "step": float(diffs[0]) if regular else None,
            })
        return result

    def sum_cells(self, point_index, counts):
        counts = np.asarray(counts)
        if counts.shape[0] != len(point_index) or np.any(counts < 0):
            raise ValueError("统计计数与结果单元无法对齐。")
        sums = np.zeros((len(self.points), *counts.shape[1:]), dtype=np.int64)
        np.add.at(sums, self.to_grid[point_index], counts)
        return sums


def short_name(target):
    return target.removeprefix("shared_variables.").removesuffix(".value")


class Batch:
    def __init__(self, meta, entry):
        self.entry = entry
        self.id = entry["id"]
        self.segment_index = int(entry["segment"])
        segments = meta["layout"]["segments"]
        self.segment = segment = segments[self.segment_index]
        self.grid = ScanGrid(segment)
        self.start, self.stop = (int(entry[key]) for key in ("result_cell_start", "result_cell_stop"))
        self.first, self.last = (int(entry[key]) for key in ("trial_start", "trial_stop"))
        offset = sum(item["trials"] for item in segments[:self.segment_index])
        width = int(segment["per_point"])
        mapping = meta["layout"]["mapping_format"]
        if (
            meta["statistics_storage"]["indexing"] != "selected-cells-v1"
            or mapping not in {"scan-recipe-v1", "scan-executions-v1"}
            or not 0 <= self.start <= self.stop <= meta["statistics_storage"]["cells"]
            or not offset <= self.first <= self.last <= offset + segment["trials"]
            or self.last - self.first != self.stop - self.start or width <= 0
        ):
            raise ValueError("扫描点与统计数组的批次范围不匹配。")
        trial = np.arange(self.first, self.last) - offset
        if mapping == "scan-executions-v1":
            # Tasks can stop mid-scan. The next saved execution starts again at its first configured point.
            executions = np.asarray(segment["execution_trials"])
            if (executions.ndim != 1 or not np.issubdtype(executions.dtype, np.integer)
                    or np.any(executions <= 0) or sum(executions) != segment["trials"]
                    or np.any(executions > len(self.grid.to_grid) * width)):
                raise ValueError("任务执行长度无法与该批次的扫描点对应。")
            starts = np.r_[0, np.cumsum(executions, dtype=np.int64)]
            trial -= starts[np.searchsorted(starts, trial, side="right") - 1]
        self.point_index = (trial // width) % len(self.grid.to_grid)
        self.sl = slice(self.start, self.stop)

    def summary(self):
        executed = self.grid.sum_cells(self.point_index, np.ones(len(self.point_index), dtype=np.int64))
        if self.id == "raw-log":
            source = "原始日志与 FPGA 扫描点表" if self.segment.get("snapshot_id") else "原始日志汇总"
        else:
            source = "FPGA 结果点表" if self.segment.get("snapshot_id") else "采集软件结果点表"
        return {
            "id": self.id, "kind": self.grid.kind, "axes": self.grid.axes(),
            "point_count": len(self.grid.planned), "executed": int(np.count_nonzero(executed)),
            "trials": self.last - self.first,
            "source": source,
        }

    def array_on_grid(self, data):
        return self.grid.sum_cells(self.point_index, data[self.sl])


class Run:
    def __init__(self, archive, path, *, manifest=None):
        self.archive, self.path = archive, path
        self.manifest = manifest or path / "processing_results/analysis.json"
        self.variants = []
        self.id, self.name = str(path), path.name
        self.stage = self.raw_stage = None
        self.record, self.meta = {}, {}
        self.batches, self.warnings = {}, []
        self.reconstructed = {}
        self.reconstruction_source = None
        self.kind = "timing"
        self.started = None
        try:
            self.started, _ = _capture_times(path, archive.read)
        except _ERRORS:
            pass
        try:
            manifest = self.manifest
            if manifest not in archive.members:
                return
            current = json.loads(archive.read(manifest))["current"]
            for phase, field in (("1", "raw_stage"), ("2", "stage")):
                if not current.get(phase):
                    continue
                candidate = manifest.parent / current[phase]
                if not candidate.is_relative_to(manifest.parent) or ".." in candidate.parts:
                    raise ValueError("归档中的数据引用超出实验文件夹。")
                setattr(self, field, candidate)
            if self.stage is None:
                return
            self.record = json.loads(archive.read(self.stage))
            self.kind = self.record.get("result_type", "timing")
            keys = {"layout", "batch_plan", "parse_config", "statistics_storage",
                    "state_mapping", "groups", "channel_ids", "comparison"}
            self.meta = _metadata(self.stage, archive.read, keys)
            if self.kind == "statistics":
                for entry in self.meta["batch_plan"]["batches"]:
                    try:
                        batch = Batch(self.meta, entry)
                        self.batches[batch.id] = batch
                    except _ERRORS as error:
                        self.warnings.append(f"批次 {entry.get('id', '?')} · {error}")
        except _ERRORS as error:
            self.warnings.append(f"结果数据无法读取 · {error}")

    def rebuild_from_log(self, donors):
        try:
            meta, entry, arrays, source = rebuild_capture(self, donors)
            batch = Batch(meta, entry)
        except _ERRORS as error:
            self.warnings.append(f"原始日志 · {error}")
            return
        self.meta = meta
        self.reconstructed = arrays
        self.reconstruction_source = source
        self.batches[batch.id] = batch
        self.kind = "statistics"
        self.warnings.append(f"由原始日志重算，共 {batch.last} 组。使用 {source['threshold_run']} 保存的通道和阈值。")
        self.warnings.extend(source["warnings"])

    @property
    def parse(self):
        return self.meta.get("parse_config", {})

    @property
    def channel_ids(self):
        return tuple(map(int, self.meta.get("channel_ids", self.parse.get("channel_ids", ()))))

    @property
    def bright(self):
        match = re.search(r"\bbright=([01])\b", self.meta.get("state_mapping", ""))
        return int(match[1]) if match else None

    @property
    def groups(self):
        return {group["id"]: tuple(map(int, group["channels"])) for group in self.meta.get("groups", ())
                if group.get("first_member") == "MSB" and len(group["channels"])}

    @property
    def target_channels(self):
        grouped = {channel for members in self.groups.values() for channel in members}
        return tuple(channel for channel in self.channel_ids if not grouped or channel in grouped)

    @property
    def external_threshold_rows(self):
        width = int(self.parse.get("points") or 0)
        if width < 3:
            return ()
        rows = (0, 1, width - 1)
        presence = tuple(map(int, self.parse.get("presence_readouts", ())))
        if presence != rows or not all(self.has_array(name, raw=True) for name in ("counts", "valid")):
            return ()
        return rows

    def array(self, name, raw=False):
        if not raw and name in self.reconstructed:
            return self.reconstructed[name]
        stage = self.raw_stage if raw else self.stage
        if stage is None:
            raise ValueError("这次实验没有保存所需统计。")
        return self.archive.array(stage.parent / f"{name}.npy")

    def has_array(self, name, raw=False):
        if not raw and name in self.reconstructed:
            return True
        stage = self.raw_stage if raw else self.stage
        return stage is not None and stage.parent / f"{name}.npy" in self.archive.members

    @cached_property
    def snapshots(self):
        results = {}
        for name in self.archive.members:
            if name.parent == self.path / "snapshots" and name.suffix == ".json":
                try:
                    results[name.stem] = json.loads(self.archive.read(name))
                except _ERRORS:
                    pass
        return results

    @cached_property
    def default_snapshot(self):
        for batch in self.batches.values():
            ident = batch.segment.get("snapshot_id")
            if ident in self.snapshots:
                return ident
        events = self.path / "experiment_events.jsonl"
        if events in self.archive.members:
            pending, accepted = None, None
            for line in self.archive.read(events).splitlines():
                try:
                    event = json.loads(line)
                except ValueError:
                    continue
                if event.get("kind") == "sequence_planned":
                    pending = event.get("snapshot_id")
                elif event.get("kind") in ("sequence_accepted", "sequence_observed") and pending in self.snapshots:
                    accepted = pending
            if accepted:
                return accepted
        return next(iter(self.snapshots), None)

    def summary(self):
        first = next(iter(self.batches.values()), None)
        return {
            "id": self.id, "name": self.name, "kind": self.kind,
            "started": self.started.isoformat() if self.started else None,
            "scan": first.summary() if first else None,
            "warning": " ".join(self.warnings),
        }

    def detail(self):
        from fpga_psk import psk_available, psk_options

        snapshots = []
        linked = {batch.segment.get("snapshot_id") for batch in self.batches.values()}
        for ident, snapshot in self.snapshots.items():
            scan = snapshot.get("scan", {})
            points = scan.get("points", ()) if scan.get("enabled") else ()
            snapshots.append({
                "id": ident, "linked": ident in linked, "count": len(points),
                "axes": list(dict.fromkeys(short_name(key) for point in points for key in point.get("values", {}))),
            })
        batches = [
            {**batch.summary(),
             "custom_groups": bool(policy and any(len(channels) >= 2 for channels in policy.supported)),
             "rate_groups": bool(policy and len(policy.rate_supported) >= 2),
             "state_counts": self.has_state_counts(batch), "effects": self.scan_effects(batch),
             "psk": psk_available(self, batch), "psk_options": psk_options(self, batch)}
            for batch in self.batches.values()
            for policy in (self.raw_policy(batch),)
        ]
        return {
            **self.summary(), "channels": list(self.channel_ids),
            "target_channels": list(self.target_channels),
            "external_threshold_rows": [row + 1 for row in self.external_threshold_rows],
            "batches": batches,
            "groups": [{"id": key, "channels": list(channels)} for key, channels in self.groups.items()],
            "readouts": int(self.parse.get("internal_readouts", 0)),
            "default_snapshot": self.default_snapshot, "snapshots": snapshots,
            "custom_groups": any(batch["custom_groups"] for batch in batches),
            "bright": self.bright, "readout_type": self.parse.get("mode"),
        }

    def raw_policy(self, batch):
        return self.raw_policies.get(batch.id)

    def has_state_counts(self, batch):
        for key in ("bright_den", *(f"{group}_counts" for group in self.groups)):
            try:
                if self.has_array(key) and self.array(key)[batch.sl].any():
                    return True
            except _ERRORS:
                continue
        return False

    def scan_effects(self, batch):
        snapshot = self.snapshots.get(batch.segment.get("snapshot_id"))
        if not snapshot:
            return []
        try:
            points = snapshot["scan"]["points"]
            baseline = points[0]["values"]
            reference = _describe_parts(read_schedule(snapshot, 0).parts)
            candidates = {}
            for index, row in enumerate(points[1:], 1):
                values = row["values"]
                changed = tuple(key for key in batch.grid.keys if baseline.get(key) != values.get(key))
                if changed:
                    candidates.setdefault(changed, index)
            isolated = [keys for keys in candidates if len(keys) == 1]
            effects = []
            for keys in isolated or list(candidates)[:1]:
                index = candidates[keys]
                stages = _describe_parts(read_schedule(snapshot, index).parts)
                changes = _delta(reference, stages, index + 1)
                effects.append({
                    "axes": list(keys),
                    "stages": list(dict.fromkeys(item["stage"] for item in changes)),
                    "dac": list(dict.fromkeys(event[0] for item in changes for side in item.get("dac", ()) for event in side)),
                })
            return effects
        except _ERRORS:
            return []

    @cached_property
    def raw_policies(self):
        policies = {}
        if not self.channel_ids:
            return policies
        for key, batch in self.batches.items():
            try:
                policy = RawPolicy(self, batch)
                if self.bright is None or not policy.verify():
                    policy.supported = [set() for _ in policy.rows]
                policy.verify_rates()
                if any(policy.supported) or policy.rate_supported:
                    policies[key] = policy
            except _ERRORS:
                continue
        return policies


class RawPolicy:
    """Recreate joint counts only after checking the masks against saved counts."""

    def __init__(self, run, batch):
        self.run, self.batch = run, batch
        meta = _metadata(run.raw_stage, run.archive.read, {"batch_plan", "layout"})
        raw = next((item for item in meta["batch_plan"]["batches"] if item["id"] == batch.id), {})
        if (raw.get("trial_start"), raw.get("trial_stop")) != (batch.first, batch.last):
            raise ValueError("逐次读出与统计批次不匹配。")
        self.raw_slice = slice(raw["cell_start"], raw["cell_stop"])
        bits, valid, cells = (run.array(key, raw=True) for key in ("bits", "valid", "cell_ids"))
        if bits.shape != valid.shape or bits.ndim != 3 or bits.shape[2] != len(run.channel_ids):
            raise ValueError("逐次读出的通道或形状无法核对。")
        if not np.array_equal(cells[self.raw_slice], np.arange(batch.first, batch.last)):
            raise ValueError("逐次读出缺少可核对的采集点编号。")
        self.bits, self.valid = bits[self.raw_slice], valid[self.raw_slice]
        presence = tuple(map(int, run.parse["presence_readouts"]))
        mode = run.parse["mode"]
        if len(presence) < 3 or not all(0 <= row < bits.shape[1] for row in presence):
            raise ValueError("装载与回捕读出位置不完整。")
        self.loading_row, self.final_row = presence[1], presence[-1]
        self.rows = tuple(row for row in range(bits.shape[1]) if row not in presence)
        if mode == "destructive":
            self.rows = (self.final_row,)
        if len(self.rows) != run.parse["internal_readouts"] or mode not in ("destructive", "repeated"):
            raise ValueError("内态读出位置无法核对。")
        self.requires_return = mode == "repeated"
        self.supported = [set() for _ in self.rows]
        self.rate_supported = set()

    def population_masks(self, indices):
        loaded = (self.bits[:, self.loading_row, indices] != 0) & (self.valid[:, self.loading_row, indices] != 0)
        returned = (self.bits[:, self.final_row, indices] != 0) & (self.valid[:, self.final_row, indices] != 0)
        return loaded, returned

    def counts(self, members, readout, checking=False):
        if not checking and not self.supported[readout].issuperset(members):
            raise ValueError("缺少可核对这些通道的逐次读出。")
        indices = [self.run.channel_ids.index(channel) for channel in members]
        row = self.rows[readout]
        loaded, returned = self.population_masks(indices)
        eligible = loaded.all(axis=1) & (self.valid[:, row, indices] != 0).all(axis=1)
        if self.requires_return:
            eligible &= returned.all(axis=1)
        bits = self.bits[:, row, indices]
        if self.run.bright == 0:
            bits = 1 - bits
        words = bits @ (2 ** np.arange(len(indices) - 1, -1, -1))
        result = np.zeros((len(bits), 2 ** len(indices)), dtype=np.int64)
        selected = np.flatnonzero(eligible)
        result[selected, words[selected]] = 1
        return result

    def verify(self):
        run, sl = self.run, self.batch.sl
        if all(run.has_array(name) for name in ("bright_num", "bright_den")):
            bright, den = (run.array(name)[sl] for name in ("bright_num", "bright_den"))
            for index, channel in enumerate(run.channel_ids):
                for readout in range(len(self.rows)):
                    if not den[:, readout, index].any():
                        continue
                    actual = self.counts((channel,), readout, checking=True)
                    if not (np.array_equal(actual[:, run.bright], bright[:, readout, index])
                            and np.array_equal(actual.sum(axis=1), den[:, readout, index])):
                        return False
                    self.supported[readout].add(channel)
        for group, channels in run.groups.items():
            expected = run.array(f"{group}_counts")[sl]
            for readout in range(len(self.rows)):
                if not expected[:, readout, :].any():
                    continue
                if not np.array_equal(self.counts(channels, readout, checking=True), expected[:, readout, :]):
                    return False
                self.supported[readout].update(channels)
        return any(self.supported)

    def verify_rates(self):
        run, sl = self.run, self.batch.sl
        if not all(run.has_array(name) for name in ("loading_num", "reloading_num")):
            return
        saved, recaptured = (run.array(name)[sl] for name in ("loading_num", "reloading_num"))
        loaded, returned = self.population_masks(list(range(len(run.channel_ids))))
        if loaded.shape != saved.shape or loaded.shape != recaptured.shape:
            return
        for i, channel in enumerate(run.channel_ids):
            if (saved[:, i].any() and np.array_equal(loaded[:, i], saved[:, i])
                    and np.array_equal(loaded[:, i] & returned[:, i], recaptured[:, i])):
                self.rate_supported.add(channel)


def _describe_parts(parts, parents=()):
    result = {}
    for i, part in enumerate(parts):
        prefix = (*parents, f"{i + 1} {part.name}")
        label = " / ".join(prefix)
        if isinstance(part, Repeat):
            result[label] = {"stage": part.name, "repeat": part.count, "one_ns": part.one_duration}
            result.update(_describe_parts(part.parts, prefix))
        else:
            result[label] = {"stage": part.name, "ns": part.duration,
                             "ttl": sorted((p.channel, p.start, p.end, p.active_high, p.period, p.duty,
                                            p.initial_high) for p in part.pulses),
                             "dac": sorted(part.dac_events)}
    return result


def _delta(before, after, point):
    result = []
    for label in dict.fromkeys([*before, *after]):
        a, b = before.get(label, {}), after.get(label, {})
        if a == b:
            continue
        change = {"point": point, "path": label, "stage": (b or a)["stage"]}
        for key in ("ns", "repeat", "one_ns"):
            if a.get(key) != b.get(key):
                change[key] = [a.get(key), b.get(key)]
        for key in ("ttl", "dac"):
            left, right = Counter(a.get(key, ())), Counter(b.get(key, ()))
            if left != right:
                change[key] = [list((left - right).elements()), list((right - left).elements())]
        result.append(change)
    return result


def timing(run, request):
    ident = request.get("snapshot") or run.default_snapshot
    if ident not in run.snapshots:
        raise ValueError("这次实验没有可用的 FPGA 快照。")
    snapshot = run.snapshots[ident]
    scan = snapshot.get("scan", {})
    rows = scan.get("points", ()) if scan.get("enabled") else ()
    offsets = list(dict.fromkeys(int(point) for point in request.get("points", [1])))
    if not offsets or len(offsets) > 3 or any(not 1 <= point <= max(1, len(rows)) for point in offsets):
        raise ValueError("请选择 1 至 3 个有效的快照点。")
    previews, changes = [], []
    reference = None
    targets = list(dict.fromkeys(key for row in rows for key in row["values"]))
    for point in offsets:
        schedule = read_schedule(snapshot, point - 1)
        description = _describe_parts(schedule.parts)
        if reference is None:
            reference = description
        else:
            changes.extend(_delta(reference, description, point))
        preview = {"point": point, "duration": schedule.duration, "values": dict(schedule.scan_values)}
        if request.get("images", True):
            sink = BytesIO()
            plot_timing(schedule, f"{run.name}  |  FPGA {point}", sink)
            preview["image"] = "data:image/png;base64," + base64.b64encode(sink.getvalue()).decode("ascii")
        previews.append(preview)
    return {
        "previews": previews, "changes": changes, "targets": targets,
        "points": [{"index": row["index"], "values": row["values"], "duration": row["duration_ns"]}
                   for row in rows],
    }


def result_points(run, batch_id):
    batch = run.batches[batch_id]
    acquired = np.bincount(batch.point_index, minlength=len(batch.grid.to_grid))
    return {"axes": batch.grid.axes(), "rows": [
        {"index": index + 1, "values": dict(zip(batch.grid.keys, batch.grid.planned[point], strict=True)),
         "trials": int(acquired[index])}
        for index, point in enumerate(batch.grid.to_grid)
    ]}
