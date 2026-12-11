"""Reproducible analysis views over recorded measurements."""

from copy import deepcopy
from csv import writer
from hashlib import sha256
from io import StringIO
from math import isclose, isfinite, sqrt
from collections import Counter
import json
import re

from arm_daily.adaptive import analyze_scans
from arm_daily.analysis import filter_channels
from arm_daily.store import encode


def acquisition_coverage(run):
    result = {}
    counts = Counter()
    events = run.path / "experiment_events.jsonl"
    if events not in run.archive.members:
        return result
    for line in run.archive.read(events).splitlines():
        try:
            event = json.loads(line)
        except (UnicodeError, ValueError):
            continue
        if not isinstance(event, dict):
            continue
        if event.get("kind") == "execution_end":
            counts[(str(event.get("name", event.get("task_id", "任务"))),
                    str(event.get("state", "unknown")))] += 1
        elif event.get("kind") == "sequence_boundary_stop":
            for key in ("completed_sequences", "completed_rounds"):
                if type(event.get(key)) is int:
                    result[key] = event[key]
        elif event.get("kind") == "run_end":
            result["end_reason"] = event.get("reason")
            result["ended_utc"] = event.get("utc")
    if counts:
        result["tasks"] = [{"task": name, "state": state, "executions": n} for (name, state), n in sorted(counts.items())]
    return result


def series(batch):
    for kind, rows in (("collective", batch["collective"]), ("groups", batch["groups"])):
        for index, row in enumerate(rows):
            yield f"{batch['id']}/{kind}/{index}", row
    for index, channel in enumerate(batch["channels"]):
        for metric, row in channel["metrics"].items():
            yield f"{batch['id']}/channel/{index}/{metric}", row | {
                "label": channel["label"], "metric": metric, "members": channel["members"]
            }


def evidence_index(report):
    return [{
        "batch": batch["id"], "axes": batch["axes"], "source": batch.get("source"),
        "task": batch.get("task"), "statistics_created": batch.get("statistics_created"),
        "points": len(batch["points"]), "observed_points": sum(n > 0 for n in batch["trial_counts"]),
        "trials": sum(batch["trial_counts"]),
        "series": [{"ref": ref, "label": row["label"], "readout": row.get("readout"),
                    "metric": row["metric"], "effective": sum(row["shots"])} for ref, row in series(batch)]
    } for batch in report["batches"]]


def wilson(count, total):
    if not total:
        return None
    z = 1.959963984540054
    p = count / total
    scale = 1 + z*z / total
    center = (p + z*z / (2*total)) / scale
    margin = z * sqrt(p*(1-p)/total + z*z/(4*total*total)) / scale
    return [max(0.0, center-margin), min(1.0, center+margin)]


def result_evidence(report, ref, start=0, limit=100):
    for batch in report["batches"]:
        for key, row in series(batch):
            if key != ref:
                continue
            end = start + limit
            fits = [
                item for item in report.get("adaptive", [])
                if item["batch"] == batch["id"] and item["label"] == row["label"]
                and item["readout"] == row.get("readout") and item["metric"] == row["metric"]
            ] if "/collective/" in ref else []
            return {
                "ref": ref, "batch": batch["id"], "label": row["label"], "metric": row["metric"],
                "readout": row.get("readout"), "members": row.get("members", []), "axes": batch["axes"],
                "task": batch.get("task"), "state_mapping": batch.get("state_mapping", report.get("state_mapping")),
                "states": row.get("states"), "start": start, "total_points": len(batch["points"]),
                "points": batch["points"][start:end], "counts": row["counts"][start:end],
                "denominator": row["shots"][start:end], "trials": batch["trial_counts"][start:end],
                "values": row.get("probability", row.get("value", []))[start:end],
                "fits": [dict(item, fit={k: v for k, v in item["fit"].items() if k in
                           {"parameters", "units", "intervals", "model", "aicc_gain", "points", "models", "residual_rms", "weak_envelope"}} if item["fit"] else None)
                         for item in fits],
                "warnings": batch.get("warnings", []),
            }
    raise ValueError("该证据编号不在此版本中。")


def local_request(note):
    """Handle explicit, bounded common commands even without Codex."""
    cleaned = note.strip().strip("。！!?？").strip()
    match = re.fullmatch(r"(?:请)?(?:只|仅)(?:看|用|保留|分析)(?:第)?\s*(\d+)\s*(?:次)?(?:读出|读取)(?:窗口)?(?:重算|复算)?", cleaned)
    if not match:
        match = re.fullmatch(r"(?:请)?(?:只|仅)(?:看|用|保留|分析)(?:读出|读取)(?:窗口)?\s*(\d+)(?:重算|复算)?", cleaned)
    if match:
        return {"readouts": [int(match.group(1))]}
    match = re.fullmatch(r"(?:请)?(?:只|仅)(?:看|用|保留|分析)(?:批次)?\s*([A-Za-z0-9_-]*[0-9][A-Za-z0-9_-]*)(?:\s*批次)?(?:\s*(?:重算|复算))?", cleaned)
    if match and not match.group(1).isdigit():
        return {"batches": [match.group(1)]}
    match = re.fullmatch(r"(?:请)?排除\s*通道\s*(\d+(?:[、,， ]+\d+)*)(?:\s*(?:重算|复算))?", cleaned)
    if match:
        return {"exclude_channels": [int(s) for s in re.split(r"[、,， ]+", match.group(1))]}
    return None


def normalize(report, options):
    if not isinstance(options, dict) or not set(options) <= {"batches", "readouts", "exclude_channels", "circuit"}:
        raise ValueError("复算配置含不支持的选项。")
    result = {}
    available_readouts = {item["readout"] for batch in report["batches"] for _, item in series(batch)
                          if item.get("readout") is not None}
    available_readouts.update(int(row["metric"].removeprefix("bright_")) for batch in report["batches"]
                              for _, row in series(batch) if row["metric"].startswith("bright_"))
    for key, allowed in (
        ("batches", {row["id"] for row in report["batches"]}),
        ("readouts", available_readouts),
        ("exclude_channels", set(report["channels"])),
    ):
        values = options.get(key, [])
        if not isinstance(values, list) or any(type(n) is not (str if key == "batches" else int) or n not in allowed
                                               for n in values):
            raise ValueError(f"{key} 包含此版本中不可核对的值。")
        if values:
            result[key] = sorted(set(values))
    if set(result.get("exclude_channels", ())) == set(report["channels"]) and report["channels"]:
        raise ValueError("请至少保留一个通道。")
    if "circuit" in options:
        c = options["circuit"]
        if (not isinstance(c, dict) or not {"initial", "basis", "targets"} <= set(c)
                or set(c) - {"initial", "basis", "targets", "weights", "group", "ideal", "source"}):
            raise ValueError("请填写线路初态、测量基和目标位串。")
        initial, basis, targets = c["initial"], c["basis"], c["targets"]
        widths = {len(row["states"][0]) for batch in report["batches"] for _, row in series(batch)
                  if row["metric"] == "states"}
        if (not isinstance(initial, str) or not re.fullmatch("[01]{1,12}", initial)
                or len(initial) not in widths or basis not in {"X", "Y", "Z"}
                or not isinstance(targets, list) or len(targets) > 32
                or any(not isinstance(target, str) or not re.fullmatch("[01]+", target)
                       or len(target) != len(initial) for target in targets)):
            raise ValueError("初态和目标位串必须与可用联合读出的比特数一致。测量基可选 X、Y 或 Z。")
        result["circuit"] = {"initial": initial, "basis": basis, "targets": sorted(set(targets)), "source": "user"}
        if group := c.get("group"):
            if not isinstance(group, str) or not any(
                row["label"] == group and len(row["states"][0]) == len(initial)
                and (not result.get("readouts") or row.get("readout") in result["readouts"])
                and (not result.get("batches") or batch["id"] in result["batches"])
                for batch in report["batches"] for row in batch["groups"]
            ):
                raise ValueError("所选原子组与初态位数或读出窗口不匹配。")
            result["circuit"]["group"] = group
        weights = c.get("weights", [])
        if "ideal" in c:
            ideal = c["ideal"]
            if weights or not isinstance(ideal, dict) or set(ideal) != set(targets):
                raise ValueError("理想分布必须对应目标位串。")
            weights = [ideal[target] for target in targets]
        if weights:
            if (not isinstance(weights, list) or len(weights) != len(targets) or len(set(targets)) != len(targets)
                    or any(type(w) not in (int, float) or not isfinite(w) or not 0 <= w <= 1 for w in weights)
                    or not isclose(sum(weights), 1, abs_tol=1e-8)):
                raise ValueError("理想概率应按目标位串顺序填写，每项在 0 到 1 之间，总和为 1。")
            result["circuit"]["ideal"] = dict(zip(targets, weights, strict=True))
    if not result:
        raise ValueError("请选择一个复算条件。")
    return result


def select_readouts(report, readouts):
    for batch in report["batches"]:
        for kind in ("collective", "groups"):
            batch[kind] = [row for row in batch[kind] if row.get("readout") in readouts
                           or row.get("readout") is None and permitted_metric(row["metric"], readouts)]
        for ch in batch["channels"]:
            ch["metrics"] = {key: value for key, value in ch["metrics"].items()
                             if permitted_metric(key, readouts)}


def permitted_metric(metric, readouts):
    return metric in {"loading", "survival"} or metric.startswith("bright_") and int(metric[7:]) in readouts


def primary(report):
    """Return the representative view together with its exact batch and series."""
    circuit = report.get("circuit")
    for batch in report["batches"]:
        if batch["axes"] and not circuit:
            fits = [item for item in report.get("adaptive", []) if item["batch"] == batch["id"] and item["fit"]]
            for fit in fits:
                for ref, row in series(batch):
                    if "/collective/" in ref and (row["label"], row.get("readout"), row["metric"]) == (
                            fit["label"], fit["readout"], fit["metric"]):
                        return batch, ref, row, fit
        rows = list(series(batch))
        joint = [(ref, row) for ref, row in rows if row["metric"] == "states"
                 and (not circuit or len(row["states"][0]) == len(circuit["initial"]))]
        if not batch["axes"] or circuit:
            individual = [(ref, row) for ref, row in joint if "/groups/" in ref
                          and (not circuit or not circuit.get("group") or row["label"] == circuit["group"])]
            if circuit and circuit.get("group") and not individual:
                continue
            candidates = individual or joint or rows
        else:
            candidates = rows
        if candidates:
            ref, row = max(candidates, key=lambda item: (len(item[1].get("states", [])), sum(item[1]["shots"])))
            return batch, ref, row, None
    return None


def describe(report):
    point_count = sum(len(batch["points"]) for batch in report["batches"])
    used = sum(sum(n > 0 for n in batch["trial_counts"]) for batch in report["batches"])
    trials = sum(sum(batch["trial_counts"]) for batch in report["batches"])
    plan_axes = report.get("plan", {}).get("axes", [])
    answer = {"batches": len(report["batches"]), "points": point_count, "observed_points": used,
              "trials": trials, "kind": "unresolved", "circuit": report.get("circuit"), "headline": "缺少可核对的统计",
              "limitations": list(report.get("warnings", [])), "coverage": evidence_index(report)}
    if report.get("status") == "historical":
        answer["limitations"].append("显示的是归档统计版本。覆盖以纳入的试验为准。")
    captured = report.get("acquisition")
    if captured:
        answer["acquisition"] = captured
    selected = primary(report)
    if not selected:
        return answer
    batch, ref, row, fit = selected
    result = {"ref": ref, "batch": batch["id"], "label": row["label"], "readout": row.get("readout"),
              "metric": row["metric"], "effective": sum(row["shots"]), "axes": batch["axes"], "fit": fit}
    answer["primary"] = result
    if batch["axes"]:
        answer["kind"] = "scan"
        answer["headline"] = "已得到候选拟合" if fit else "已得到逐点实测"
        result["planned_axes"] = plan_axes
        if batch["axes"] and plan_axes and not (fit and fit.get("axis_alias")) and [(a["name"], a.get("unit")) for a in batch["axes"]] != [
                (a["name"], a.get("unit")) for a in plan_axes]:
            answer["limitations"].append("统计横轴与 FPGA 编译轴不同。用于物理标定前需核对序列与点位的对应。")
        if not fit:
            observed = [item for item in report.get("adaptive", []) if item["batch"] == batch["id"]]
            if observed:
                answer["headline"] = "已检验候选模型，保留逐点实测"
                answer["limitations"].extend(dict.fromkeys(item["notes"][-1] for item in observed if item["notes"]))
            else:
                answer["limitations"].append("尚无适用的自动拟合。逐点计数和扫描配置仍可查看。")
    elif row["metric"] == "states":
        answer["kind"] = "circuit"
        # Fixed-point results use a single joint distribution and its actual joint denominator.
        populated = [i for i, n in enumerate(row["shots"]) if n]
        if len(populated) != 1:
            answer["limitations"].append("该统计含多个有效类别。请逐点查看联合布居。")
            return answer
        index = populated[0]
        counts, shots = row["counts"][index], row["shots"][index]
        result["population"] = [{"state": label, "count": count, "value": count/shots,
                                 "interval": wilson(count, shots)} for label, count in zip(row["states"], counts)]
        circuit = answer["circuit"]
        if circuit and "ideal" in circuit:
            for row in result["population"]:
                row["ideal"] = circuit["ideal"].get(row["state"], 0.0)
        if circuit and circuit["targets"]:
            count = sum(v["count"] for v in result["population"] if v["state"] in circuit["targets"])
            result["target"] = {"states": circuit["targets"], "count": count, "effective": shots,
                                "value": count/shots, "interval": wilson(count, shots)}
            answer["headline"] = "已估计目标位串占比"
        else:
            answer["headline"] = "已得到固定线路的联合布居"
            answer["limitations"].append("目标位串待配置。当前可查看各输出态布居。")
        answer["limitations"].append("当前结果为布居统计。相干性和 GHZ 保真度需要配套测量。")
    else:
        answer["kind"] = "statistics"
        answer["headline"] = "已得到读出统计"
    return answer


def compare(before, after):
    left, right = describe(before), describe(after)
    fields = ("batches", "observed_points", "trials")
    delta = {key: [left[key], right[key]] for key in fields}
    l, r = left.get("primary", {}), right.get("primary", {})
    match = all(l.get(k) == r.get(k) for k in ("batch", "label", "readout", "metric"))
    pairs = []
    if match and l and r:
        delta["effective"] = [l["effective"], r["effective"]]
        lf, rf = (v.get("fit") or {} for v in (l, r))
        lparams, rparams = (v.get("parameters", {}) for v in (lf, rf))
        lunits, runits = (v.get("units", {}) for v in (lf, rf))
        for key in sorted(set(lparams) & set(rparams)):
            if lunits.get(key) == runits.get(key):
                pairs.append({"name": key, "unit": lunits.get(key), "before": lparams[key], "after": rparams[key],
                              "before_interval": lf.get("intervals", {}).get(key), "after_interval": rf.get("intervals", {}).get(key)})
    target = None
    if match and l.get("target") and r.get("target") and left["circuit"] == right["circuit"]:
        target = {"before": l["target"], "after": r["target"]}
    return {"counts": delta, "fits": pairs, "target": target, "same_observable": bool(match and l and r),
            "before_headline": left["headline"], "after_headline": right["headline"]}


def revise(catalog, data, options, note):
    original = data["report"]
    options = normalize(original, options)
    report = deepcopy(original)
    for key in ("adaptive", "confirmation", "inference", "codex_review"):
        report.pop(key, None)
    if kept := options.get("batches"):
        report["batches"] = [batch for batch in report["batches"] if batch["id"] in kept]
    if excluded := options.get("exclude_channels"):
        filter_channels(report, set(excluded))
    if readouts := options.get("readouts"):
        select_readouts(report, set(readouts))
    if circuit := options.get("circuit"):
        report["circuit"] = circuit
    if not any(list(series(batch)) for batch in report["batches"]):
        raise ValueError("所选条件下没有可核对的统计。")
    if report.get("circuit") and report["circuit"].get("group") and primary(report) is None:
        raise ValueError("所选条件移除了该线路的配置分组。请从旧版本重新选择分组。")
    analyze_scans(report)
    report["reanalysis"] = {"base_version": data["version"], "base_fingerprint": data["fingerprint"], "options": options,
                            "before_after": compare(original, report)}
    fingerprint = sha256(encode(["arm-local-reanalysis-v1", data["fingerprint"], options]).encode()).hexdigest()
    return catalog.save(data, fingerprint, report, data["snapshot"], note=note or "本地复算")


def csv_export(report):
    out = StringIO(newline="")
    csv = writer(out)
    csv.writerow(["evidence_ref", "batch", "label", "readout", "metric", "coordinates", "state",
                  "count", "denominator", "estimate", "low_95", "high_95"])
    for batch in report["batches"]:
        for ref, row in series(batch):
            for index, coords in enumerate(batch["points"]):
                n = row["shots"][index]
                counts = row["counts"][index]
                for state, count in (zip(row["states"], counts) if row["metric"] == "states" else [("", counts)]):
                    value = count / n if n else None
                    low, high = wilson(count, n) or [None, None]
                    csv.writerow([ref, batch["id"], row["label"], row.get("readout"), row["metric"], encode(coords),
                                  state, count, n, value, low, high])
    return ("\ufeff" + out.getvalue()).encode("utf-8")
