"""Link controller-recorded acquisition counts to individual CZ hardware runs."""

from collections import defaultdict
from hashlib import sha256
import json
from pathlib import PureWindowsPath

from arm_daily.analysis import rate_record
from arm_daily.store import encode
from readout_plot import _archive_members


CALIBRATION = "calibration-measurements.jsonl"
OPTIMIZATION = "measurements.jsonl"
UNITS = {"t_420": "ns", "t_ramsey": "ns", "t_microwave": "ns", "cz_1013_rf_10khz": "10 kHz"}


def acquisition_rows(members):
    matches = defaultdict(list)
    for path, payload in members:
        if path.name not in {CALIBRATION, OPTIMIZATION}:
            continue
        for line in payload.splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            source = row.get("source")
            if not isinstance(source, str) or not source:
                continue
            allowed = ("kind", "axis", "values", "shots", "counts", "pair_channels", "single_channels",
                       "external_thresholds", "raw_sha256", "point", "pair", "single", "pair_groups",
                       "single_groups", "stage", "frequency", "phase", "pulse", "task")
            evidence = {key: row[key] for key in allowed if key in row}
            evidence["origin"] = str(path)
            matches[PureWindowsPath(source).name.casefold()].append(evidence)
    return {name: items[0] for name, items in matches.items() if len(items) == 1}


def to_statistics(row):
    slots = row.get("counts")
    values = row.get("values", [])
    axis = row.get("axis")
    if slots is None and all(isinstance(row.get(key), dict) for key in ("pair", "single")):
        slots = [{key: [row[key].get("success"), row[key].get("total")] for key in ("pair", "single")}]
    if not isinstance(slots, list) or not slots or len(slots) != max(1, len(values)):
        return None
    axes = [{"name": axis, "target": axis, "unit": UNITS.get(axis), "values": values}] if axis and values else []
    result = {"id": "controller", "source": "控制器保存的分子及有效分母", "axes": axes,
              "points": [[value] for value in values] if axes else [[]],
              "trial_counts": [int(row.get("shots", 0))] * len(slots),
              "collective": [], "groups": [], "channels": [], "warnings": []}
    if len(result["points"]) != len(slots):
        return None
    pairs = row.get("pair_channels") or []
    sites = row.get("single_channels") or []
    for key, label, selected in (
        ("pair", "控制器双体评分", [site for pair in pairs for site in pair]),
        ("single", "控制器单体评分", sites),
        ("odd", "控制器奇数事件比例", [site for pair in pairs for site in pair]),
    ):
        if all(isinstance(slot.get(key), list) and len(slot[key]) == 2 for slot in slots):
            stat = rate_record([slot[key][0] for slot in slots], [slot[key][1] for slot in slots])
            result["collective"].append({"label": label, "members": selected, "metric": key, **stat})
    for i, pair in enumerate(pairs):
        for key in ("pair", "odd"):
            if all(len(slot.get("pairs", [])) > i and key in slot["pairs"][i] for slot in slots):
                saved = [slot["pairs"][i][key] for slot in slots]
                result["groups"].append({"label": f"组 {i+1}", "members": pair, "metric": key,
                                         **rate_record([count[0] for count in saved], [count[1] for count in saved])})
    for i, channel in enumerate(sites):
        if all(len(slot.get("sites", [])) > i for slot in slots):
            saved = [slot["sites"][i] for slot in slots]
            result["channels"].append({"label": f"{channel:02}", "members": [channel],
                                       "metrics": {"single": rate_record([item[0] for item in saved],
                                                                        [item[1] for item in saved])}})
    return result if result["collective"] else None


def attach(report, row, capture_hash):
    if not row:
        return False
    existing_hash = row.get("raw_sha256")
    if existing_hash and capture_hash and existing_hash != capture_hash:
        return False
    statistics = to_statistics(row)
    if statistics is None:
        return False
    report.update(status="controller_linked", batches=[statistics], kind="controller-linked",
                  channels=sorted({*row.get("single_channels", []),
                                   *(ch for group in row.get("pair_channels", []) for ch in group)}),
                  groups={f"g{i}": members for i, members in enumerate(row.get("pair_channels", []))},
                  controller_link={key: row[key] for key in ("origin", "kind", "stage", "point", "task", "raw_sha256")
                                   if key in row})
    report.pop("diagnostic", None)
    report["warnings"].append("指标来自匹配的 CZ 控制器计数记录，按控制器的定义和有效分母展示。")
    return True


def link_archived(catalog, path, emit=print):
    rows = acquisition_rows(_archive_members(path, lambda p: p.name in {CALIBRATION, OPTIMIZATION}))
    installed = 0
    for item in catalog.list():
        if item["source"] != str(path) or item["status"] != "needs_evidence":
            continue
        row = rows.get(item["name"].casefold())
        if row is None:
            continue
        data = catalog.detail(item["id"], include_snapshot=True)
        report = data["report"]
        try:
            linked = attach(report, row, report.get("capture_hash"))
        except (TypeError, ValueError, IndexError, KeyError):
            continue
        if linked:
            report.pop("interpretation", None)
            report.pop("inference", None)
            fingerprint = sha256(encode([data["fingerprint"], row]).encode()).hexdigest()
            catalog.save(item, fingerprint, report, data["snapshot"])
            installed += 1
    emit(f"CZ 控制器 · 关联并验证 {installed} 条按次实验计数")
    return installed
