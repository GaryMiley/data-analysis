"""Discover source runs, calculate local reports, and save revisions."""

from collections import Counter
from datetime import date, datetime
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np

from arm_daily.adaptive import analyze_scans
from arm_daily.analysis import calculate, snapshot_plan
from arm_daily.controller import CALIBRATION, acquisition_rows, attach
from arm_daily.store import encode
from arm_daily.workflow import acquisition_coverage
from fpga_raw_capture import _photon_counts
from fpga_workbench import Archive


ARCHIVES = {".rar", ".zip"}
KNOWN_SUMMARIES = {"result.json", "calibration.json"}
PIPELINE_VERSION = "arm-mac-workflow-5"
INVENTORY_REVISION = 2
DATA_ERRORS = (KeyError, TypeError, ValueError, IndexError, OSError, ArithmeticError)


def want_member(path):
    return path.name in {"experiment.json", "processing_config.json"} or (
        bool(path.parts and path.parts[0] == "CZ gate control") and
        path.name in {*KNOWN_SUMMARIES, "settings.json", "measurements.jsonl", CALIBRATION}
    )


def json_member(archive, path):
    if path not in archive.members:
        return {}
    value = json.loads(archive.read(path))
    return value if isinstance(value, dict) else {}


def iso_date(name):
    match = re.search(r"(?<!\d)(20\d{6})[_-]?(\d{6})?(?!\d)", name)
    if match:
        try:
            return datetime.strptime(match[1] + (match[2] or "000000"), "%Y%m%d%H%M%S").isoformat()
        except ValueError:
            pass
    return ""


def input_sources(root):
    if root.is_file() and root.suffix.lower() in ARCHIVES:
        yield root
        return
    if (root / "session.json").is_file() or (root / "experiment.json").is_file():
        yield root
        return
    for path in sorted(root.iterdir(), key=lambda x: x.name):
        if path.name.startswith("._"):
            continue
        if path.is_file() and path.suffix.lower() in ARCHIVES:
            yield path
        elif path.is_dir() and not path.is_symlink():
            if any(path.rglob("session.json")) or any(path.rglob("experiment.json")):
                yield path


def identify(run, controller_row=None):
    archive, path = run.archive, run.path
    session = json_member(archive, path / "session.json")
    experiment = json_member(archive, path / "experiment.json")
    started = run.started.isoformat() if run.started else iso_date(path.name) or iso_date(str(path))
    if not started:
        raise ValueError("缺少实验日期。")
    capture_hash = session.get("raw_sha256")
    manifest_key = path / "processing_results/analysis.json"
    analysis_source = json_member(archive, manifest_key).get("saved_source", {})
    ident = experiment.get("run_id") or session.get("session_id") or str(path).casefold()
    inputs = [PIPELINE_VERSION, str(ident), str(capture_hash), run.default_snapshot or ""]
    snapshot_member = path / "snapshots" / f"{run.default_snapshot}.json"
    if snapshot_member in archive.members:
        inputs.append(sha256(archive.read(snapshot_member)).hexdigest())
    for name in ("parts.jsonl", "experiment_events.jsonl", "processing_config.json", "processing_results/analysis.json"):
        if path / name in archive.members:
            inputs.append(sha256(archive.read(path / name)).hexdigest())
    for variant in (run, *run.variants):
        if variant is not run:
            inputs.append([str(variant.manifest), sha256(archive.read(variant.manifest)).hexdigest()])
        for stage in (variant.raw_stage, variant.stage):
            if stage is None:
                continue
            for member in sorted(member for member in archive.members if member.parent == stage.parent):
                inputs.append([str(member.relative_to(path)), sha256(archive.read(member)).hexdigest()])
    if controller_row:
        inputs.append(sha256(encode(controller_row).encode()).hexdigest())
    if run.reconstruction_source:
        inputs.append(encode(run.reconstruction_source))
    return ({"id": sha256(str(ident).encode()).hexdigest()[:28], "name": run.name,
             "started": started, "date": started[:10], "source": str(archive.path)},
            sha256(encode(inputs).encode()).hexdigest(), capture_hash, analysis_source, session)


def selection(run):
    selected = list(run.target_channels)
    groups = {key: tuple(members) for key, members in run.groups.items()}
    config = json_member(run.archive, run.path / "processing_config.json")
    for source in config.get("sources", {}).values():
        if not isinstance(source, dict):
            continue
        request = source.get("modes", {}).get(run.parse.get("mode"), {}).get("request", {})
        channels = request.get("channels")
        if isinstance(channels, list) and channels and all(ch in run.channel_ids for ch in channels):
            selected = list(dict.fromkeys(channels))
            proposed = [tuple(group) for group in request.get("groups", ())]
            known = {members: key for key, members in groups.items()}
            groups = {known.get(members, ""): members for members in proposed if members in known
                      and all(ch in selected for ch in members)} if proposed else {
                          key: members for key, members in groups.items() if set(members) <= set(selected)}
            break
    return selected, groups


def raw_diagnostic(run):
    # Preserve photon-count evidence when no trusted readout frame can be formed.
    try:
        counts = _photon_counts(run)
    except DATA_ERRORS as error:
        return {"warning": str(error)}
    if counts.shape[1] != 24:
        return {"rows": int(len(counts)), "columns": int(counts.shape[1]),
                "warning": "无法确认原始列与 00–23 探测通道对应。"}
    limit = 250
    histogram = np.stack([np.bincount(np.minimum(counts[:, ch], limit), minlength=limit + 1)
                          for ch in range(counts.shape[1])])
    return {"rows": int(len(counts)), "columns": 24, "mean": counts.mean(axis=0).tolist(),
            "histogram": histogram.tolist(), "last_bin_overflow": limit,
            "warning": "这是按原始列汇总的光子计数。缺少可核对的通道映射、读出分窗或阈值时，无法转换为量子态或门指标。"}


def inspect_run(run, capture_hash, analysis_source, emit=lambda _message: None, controller_row=None,
                preview=lambda _record: None):
    snapshot = run.snapshots.get(run.default_snapshot, {})
    channels, groups = selection(run)
    warnings = list(run.warnings)
    saved_hash = analysis_source.get("raw_sha256")
    status = "snapshot"
    if run.reconstruction_source:
        status = "recomputed"
    elif run.batches or run.kind == "internal_calibration":
        status = "imported"
    if saved_hash and capture_hash and saved_hash != capture_hash:
        status = "historical"
        warnings.append("旧分析的原始指纹与归档会话不同。此版本对应包内保存的旧统计，采集补记部分未合入。")
    plan = snapshot_plan(snapshot)
    preview({"name": run.name, "plan": plan, "snapshot": snapshot})
    if plan["axes"]:
        variables = " × ".join(ax["name"] + (" " + ax["unit"] if ax["unit"] else "")
                              for ax in plan["axes"])
        emit(f"{run.name} · {variables} · {len(plan['points'])} 个编程点")
    run.array = lru_cache(maxsize=22)(run.array)
    try:
        batches, calibration = calculate(run, channels, groups)
    finally:
        run.array.cache_clear()
    acquisition = acquisition_coverage(run)
    mappings = {str(run.meta["state_mapping"])} if run.meta.get("state_mapping") else set()
    if run.variants:
        for index, variant in enumerate(run.variants, 1):
            try:
                variant_channels, variant_groups = selection(variant)
                variant_batches, _ = calculate(variant, variant_channels, variant_groups)
            except DATA_ERRORS as error:
                warnings.append(f"任务 {index} 的存档统计无法读取 · {error}")
                continue
            warnings.extend(f"任务 {index} · {warning}" for warning in variant.warnings)
            for batch in variant_batches:
                stored_batch = variant.batches[batch["id"]]
                batch.update(id=f"task{index}-{batch['id']}",
                             task=stored_batch.segment.get("name") or variant.manifest.parent.name,
                             snapshot_id=stored_batch.segment.get("snapshot_id"),
                             state_mapping=variant.meta.get("state_mapping"),
                             statistics_created=variant.record.get("created_utc"))
                batches.append(batch)
            if variant_batches:
                channels = sorted(set(channels) | set(variant_channels))
                if mapping := variant.meta.get("state_mapping"):
                    mappings.add(mapping)
                status = "historical"
        if batches:
            warnings.append("按任务显示归档中已保存的统计。队列完成次数与已纳入统计的试验次数分开列出。")
            if not snapshot:
                first = next((v for v in run.variants if v.batches), None)
                if first:
                    snapshot = first.snapshots.get(first.default_snapshot, {})
    quantitative = bool(batches and any(batch["collective"] or batch["groups"] for batch in batches)) or bool(
        calibration and calibration.get("histograms"))
    report = {"status": status if quantitative else "needs_evidence", "plan": plan,
              "snapshot_id": run.default_snapshot, "snapshot_choices": list(run.snapshots),
              "channels": channels, "groups": groups, "readout": run.parse.get("mode"),
              "kind": run.kind, "batches": batches, "calibration": calibration, "warnings": warnings,
              "capture_hash": capture_hash, "result_hash": saved_hash, "reconstruction": run.reconstruction_source,
              "acquisition": acquisition}
    if len(mappings) == 1:
        report["state_mapping"] = next(iter(mappings))
    if not quantitative and not attach(report, controller_row, capture_hash):
        report["diagnostic"] = raw_diagnostic(run)
    analyze_scans(report)
    return report, snapshot


def controller_summaries(archive, start):
    for path in sorted(archive.members, key=str):
        if path.name not in KNOWN_SUMMARIES or path.parts[0] != "CZ gate control":
            continue
        raw = json_member(archive, path)
        if (path.name == "result.json" and "best" not in raw
                or path.name == "calibration.json" and not (
                    "status" in raw and ("checks" in raw or "steps" in raw))):
            continue
        label = "CZ 控制器寻优" if path.name == "result.json" else "CZ 控制器校准"
        settings_path = path.parent / "settings.json"
        settings = raw.get("settings") or json_member(archive, settings_path)
        extra = path.parent / "measurements.jsonl"
        measurements = []
        starts = []
        if extra in archive.members:
            for line in archive.read(extra).splitlines():
                row = json.loads(line)
                source = str(row.get("source", "")).replace("\\", "/").rsplit("/", 1)[-1]
                if recorded := iso_date(source):
                    starts.append(recorded)
                measurements.append({key: row[key] for key in ("stage", "point", "shots", "pair", "single") if key in row})
        started = iso_date(path.parent.name) or (min(starts) if starts else "")
        if not started or started[:10] < start:
            continue
        clean = {key: value for key, value in raw.items() if key != "output"}
        keys = list(dict.fromkeys(key for row in measurements for key in row.get("point", {})))
        plan = {"axes": [{"name": key, "target": key} for key in keys],
                "points": [{"index": i, "values": row["point"]} for i, row in enumerate(measurements, 1)
                           if "point" in row], "fixed": {}}
        report = {"status": "controller", "kind": "controller", "plan": plan, "batches": [], "channels": [],
                  "groups": {}, "controller": clean, "controller_settings": settings, "measurements": measurements,
                  "warnings": ["结果来自控制器记录的优化评分与校准检查，物理门保真度需独立表征。"]}
        identity = sha256(str(path).encode()).hexdigest()
        data_hash = sha256(encode([clean, measurements, settings]).encode()).hexdigest()
        yield {"id": identity[:28], "started": started, "date": started[:10],
               "name": f"{path.parent.name} {label}", "source": str(archive.path)}, data_hash, report


def process_folder(catalog, root, start="", emit=lambda _message: None, preview=lambda _record: None):
    root = Path(root).resolve(strict=True)
    earliest = date.fromisoformat(start).isoformat() if start else ""
    total = Counter()
    sources = []
    for path in input_sources(root):
        stat = path.stat()
        cached = catalog.source(path, stat) if path.is_file() else None
        if (cached and cached.get("pipeline_version") == PIPELINE_VERSION and cached.get("complete")
                and cached.get("inventory_revision") == INVENTORY_REVISION
                and earliest >= cached.get("start", "")):
            total["archive_reused"] += 1
            total["reused"] += cached.get("total", 0) if earliest == cached.get("start", "") else sum(
                count for day, count in cached.get("dates", {}).items() if day >= earliest)
            sources.append(cached | {"reused": True})
            emit(f"{path.name} · 归档已核对")
            continue
        emit(f"{path.name} · 正在读取")
        result = Counter()
        days = Counter()
        run_ids = set()
        issues = []
        archive = None
        inventory = None
        try:
            archive = Archive(path, extra_members=want_member, allow_empty=True)
            inventory = Counter(discovered=len(archive.runs), recorded=0, before_start=0, pending=0, errors=0)
            controller_rows = acquisition_rows((member, archive.read(member)) for member in archive.members
                                               if member.name in {CALIBRATION, "measurements.jsonl"})
            for run in archive.runs.values():
                try:
                    controller_row = controller_rows.get(run.name.casefold())
                    record, fingerprint, raw_hash, saved_source, session = identify(run, controller_row)
                    if record["date"] < earliest:
                        result["before_start"] += 1
                        inventory["before_start"] += 1
                        continue
                    if session.get("state") in {"running", "capturing", "open"}:
                        result["pending"] += 1
                        inventory["pending"] += 1
                        continue
                    days[record["date"]] += 1
                    if catalog.has(record["id"], fingerprint):
                        result["reused"] += 1
                        inventory["recorded"] += 1
                        run_ids.add(record["id"])
                        continue
                    try:
                        report, snapshot = inspect_run(run, raw_hash, saved_source, emit, controller_row, preview)
                    except DATA_ERRORS as error:
                        snapshot = run.snapshots.get(run.default_snapshot, {})
                        report = {"status": "needs_evidence", "kind": run.kind, "plan": snapshot_plan(snapshot),
                                  "channels": [], "groups": {}, "batches": [], "warnings": [str(error)],
                                  "diagnostic": raw_diagnostic(run)}
                    catalog.save(record, fingerprint, report, snapshot)
                    inventory["recorded"] += 1
                    run_ids.add(record["id"])
                    result[report["status"]] += 1
                except DATA_ERRORS as error:
                    result["errors"] += 1
                    inventory["errors"] += 1
                    issues.append(f"{run.name} · {error}")
            for record, fingerprint, report in controller_summaries(archive, earliest):
                days[record["date"]] += 1
                if catalog.has(record["id"], fingerprint):
                    result["reused"] += 1
                else:
                    catalog.save(record, fingerprint, report, {})
                    result["controller"] += 1
                run_ids.add(record["id"])
        except Exception as error:
            # An unreadable source must not stop the rest of the folder.
            result["errors"] += 1
            issues.append(f"{type(error).__name__}: {error}")
        finally:
            if archive is not None:
                archive.close()
        recognized = sum(days.values())
        if not recognized and not result["errors"] and not result["before_start"]:
            result["non_experiment_sources"] += 1
        if inventory is not None:
            inventory["unaccounted"] = inventory["discovered"] - sum(
                inventory[key] for key in ("recorded", "before_start", "pending", "errors"))
        outcome = {"source": path.name, "start": earliest, "total": recognized, "dates": dict(days),
                   "pipeline_version": PIPELINE_VERSION,
                   "run_ids": sorted(run_ids),
                   "inventory_revision": INVENTORY_REVISION,
                   "complete": bool(inventory is not None and not inventory["unaccounted"]
                                    and not result["errors"] and not result["pending"]),
                   "counts": dict(result), "issues": issues, "inventory": dict(inventory) if inventory is not None else None}
        if path.is_file() and path.stat().st_mtime_ns == stat.st_mtime_ns:
            catalog.record_source(path, stat, outcome)
        sources.append(outcome)
        total.update(result)
        emit(f"{path.name} · {recognized} 条 · {dict(result)}")
    return {"counts": dict(total), "sources": sources, "catalog_count": len(catalog.list())}
