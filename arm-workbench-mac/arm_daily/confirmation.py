"""Verify each result version against the evidence from that experiment."""

from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from hashlib import sha256
from math import sqrt
from subprocess import TimeoutExpired
import os

from arm_daily.codex_bridge import STRINGS, TEXT, object_schema
from arm_daily.codex_corrections import MODELS, correction, correction_summary, inspectable_curves
from arm_daily.store import encode


CONFIRMATION_REVISION = 2
VERDICTS = ("supported", "limited", "needs_review")
FIELDS = {
    "key": TEXT, "verdict": {"type": "string", "enum": list(VERDICTS)}, "summary": TEXT, "limits": STRINGS,
}
ACTIONS = {"type": "array", "items": object_schema({
    "ref": TEXT, "observable": TEXT, "protocol": {"type": "string", "enum": list(MODELS)}, "reason": TEXT,
})}
SCHEMA = object_schema({"entries": {"type": "array", "items": object_schema(FIELDS | {"actions": ACTIONS})}})
CORRECTION_SCHEMA = object_schema({"entries": {"type": "array", "items": object_schema(FIELDS)}})
PROMPT = """对用户的 ARM 实验结果逐条确认，输入是同一次实验同一结果版本的实测和拟合摘要。
为每个输入 key 恰好输出一条中文结果，原样保留 key。每条根据自己的数据判断，不借用其他记录的数值。
summary 用一到两句话，指出本次实际扫描或观测量、主要数值或趋势、物理意义或可用参数。没有定量结果时指出具体原因。
limits 给出至多两条本次主要限制或需核对项。不要使用工具、生成代码或访问其他文件。
supported 表示摘要中的实测结论有足够证据；limited 表示有可信实测但缺少拟合、读出标定、对照或其他物理结论的依据；
needs_review 表示缺少可核对的统计或来源互相冲突。分组和通道的数字保留在界面，不在摘要中枚举整张表。
分析 Rabi 时可解释周期和候选半周期，只有标定支持时才视为 π 脉冲。
Ramsey 的 T2_star 只来自有效自由演化包络，PHASE 控制时长的扫描只描述控制响应。
联合位串为同次观测得到，奇偶性用偶态减奇态。没有角度标定就沿用原始控制量单位。
不要从存活率推出奇偶性或门保真度。不要从单条奇偶性曲线推出 Bell/GHZ 保真度。
batch_totals 和 fit_totals 覆盖全实验。batches 和 fits 补充典型批次明细，不能把同批次的单项数值当成全实验均值。
必须根据 fit_totals.models 判断各批次采用哪些模型。样本明细中出现的模型不能推广至所有批次。
先对照 programmed axes 与各批次实际 measured_axes。逐点抽查 curves 中的 samples_x_y_n，分别是实测横轴、统计值、有效分母。
检查周期或谱谷漏拟合、选错模型或读出、以及把扫描元数据或覆盖误当成物理结论的问题。
发现有数据支撑的漏拟合或错误拟合时，在 actions 逐项给出证据里的 ref、observable、protocol 和依据 reason。
类型待确认但有可信振荡时用 empirical_period，只有实际时序支持时才标为 Rabi、Ramsey 或 Echo。频谱谷用 frequency_scan。
按实际扫描长度、空点、分母和残差判断，抽样后的曲线可能混叠。已经充分处理或确实缺证据的条目，actions 为空。
没有定量证据时说明需要什么。只使用提供的数值、单位、批次和读出。"""

CORRECTION_PROMPT = """对每条实验的 Codex 补算作最终判读。原样返回每条 key。
对照 first_review 与 corrections 中的真实计算结果。只有 status 为 computed 才能引用其中拟合参数。
说明补算的观测量、模型和参数，指出它怎样更正或补充了原判读。若拟合未通过，解释原因及仍需证据。
empirical_period 的周期只描述实测轴上的响应，物理协议仍需确认。多脉冲序列的周期不直接当作孤立脉冲校准。
supported 是实测结论有据，limited 是有可信实测但有适用限制，needs_review 是仍缺少关键证据。
summary 限两句话，limits 至多两条，不发起新请求或使用工具。"""


def bounds(values):
    valid = [value for value in values if isinstance(value, (int, float))]
    return [round(min(valid), 5), round(max(valid), 5)] if valid else []


def evidence_for(key, name, report):
    plan = report.get("plan", {})
    evidence = {"key": key, "name": name, "status": report.get("status", ""), "kind": report.get("kind", ""),
                "axes": plan.get("axes", []), "readout": report.get("readout"),
                "channels": report.get("channels", []), "groups": report.get("groups", {}),
                "state_mapping": report.get("state_mapping"), "warnings": report.get("warnings", [])[:3]}
    if circuit := report.get("circuit"):
        evidence["circuit"] = circuit
    evidence["stages"] = plan.get("stages", [])[:25]
    batches = report.get("batches", [])
    fits = report.get("adaptive", [])
    coverage = {item["batch"]: item for item in report.get("fit_coverage", [])}
    evidence["batch_count"] = len(batches)
    evidence["batch_totals"] = {
        "acquisitions": sum(sum(batch["trial_counts"]) for batch in batches),
        "collective": dict(Counter(row["metric"] for batch in batches for row in batch["collective"])),
        "group_series": sum(len(batch.get("groups", [])) for batch in batches),
        "channel_results": sum(len(batch.get("channels", [])) for batch in batches),
    }
    evidence["batches"] = []
    ranked_batches = sorted(batches, key=lambda item: coverage.get(item["id"], {}).get("state") not in {
        "review_shape", "unknown_protocol", "insufficient_fit", "partial_fit", "missing_observable", "fit_error"})
    evidence["scan_coverage"] = [{"id": batch["id"], "state": coverage.get(batch["id"], {}).get("state"),
                                  "axes": [{"name": a["name"], "unit": a.get("unit")} for a in batch.get("axes", [])]}
                                 for batch in batches]
    for batch in ranked_batches[:4]:
        batch_evidence = {"id": batch["id"], "points": len(batch["points"]),
                          "axis_ranges": [bounds(axis) for axis in zip(*batch["points"])],
                          "measured_axes": [{"name": a["name"], "unit": a.get("unit")} for a in batch.get("axes", [])],
                          "acquisitions": sum(batch["trial_counts"]), "series": [],
                          "group_series": len(batch.get("groups", [])),
                          "channel_series": len(batch.get("channels", []))}
        for row in batch["collective"][:8]:
            series = {"metric": row["metric"], "readout": row.get("readout"),
                      "n": sum(row["shots"]), "valid_points": sum(n > 0 for n in row["shots"])}
            if row["metric"] == "states":
                series["parity"] = bounds(row["parity"])
                series["populations"] = {state: bounds(p) for state, p in
                                         zip(row["states"], zip(*row["probability"]))}
            else:
                series["range"] = bounds(row["value"])
            batch_evidence["series"].append(series)
        if batch.get("warnings"):
            batch_evidence["warnings"] = batch["warnings"][:2]
        if batch_evidence["measured_axes"]:
            recipes = {(item["label"], item["observable"], item.get("readout")): item for item in fits
                       if item["batch"] == batch["id"]}
            batch_evidence["curves"] = inspectable_curves(batch, recipes)
        evidence["batches"].append(batch_evidence)
    evidence["fit_count"] = len(fits)
    evidence["fit_totals"] = {}
    for protocol in sorted({item["protocol"] for item in fits}):
        related = [row["fit"] for row in fits if row["protocol"] == protocol]
        parameters = {}
        for fit in (fit for fit in related if fit):
            for parameter, value in fit["parameters"].items():
                if parameter in {"period", "contrast", "half_period", "T2_star", "T2_echo",
                                 "rabi_frequency_hz", "fringe_frequency_hz", "center_1", "center_2", "splitting"}:
                    label = f"{parameter} ({fit['units'].get(parameter, '1')})"
                    parameters.setdefault(label, []).append(value)
        evidence["fit_totals"][protocol] = {
            "supported": sum(bool(fit) for fit in related), "tested": len(related),
            "models": dict(Counter(fit["model"] for fit in related if fit)),
            "parameter_ranges": {label: bounds(values) for label, values in parameters.items()},
        }
    evidence["fits"] = []
    for item in fits[:8]:
        fit = item["fit"]
        measured = {key: item[key] for key in ("protocol", "batch", "readout", "observable")}
        if fit:
            measured.update(model=fit["model"], parameters={k: round(value, 6) for k, value in fit["parameters"].items()},
                            units=fit["units"], points=fit["points"], aicc_gain=round(fit["aicc_gain"], 3),
                            residual_rms=round(sqrt(sum(r*r for r in fit["residuals"]) / len(fit["residuals"])), 5))
        else:
            measured["status"] = "no_supported_fit"
        evidence["fits"].append(measured)
    if report.get("inference") and not fits:
        evidence["optimization"] = [row for row in report["inference"][:4] if row["method"] == "best_observed"]
    if controller := report.get("controller"):
        evidence["controller"] = {k: controller.get(k) for k in ("status", "reason", "best")}
    if calibration := report.get("calibration"):
        evidence["calibration"] = {"histogram_channels": len(calibration.get("histograms", [])),
                                   "warning": calibration.get("warning")}
    if diagnostic := report.get("diagnostic"):
        evidence["diagnostic"] = {k: diagnostic.get(k) for k in ("warning", "rows")}
    return evidence


def confirmation_record(answer, evidence, corrections=()):
    if (not answer or answer.get("verdict") not in VERDICTS or not answer.get("summary", "").strip()
            or not isinstance(answer.get("limits"), list)):
        return None
    verdict = "needs_review" if evidence["status"] == "needs_evidence" else answer["verdict"]
    return {"revision": CONFIRMATION_REVISION, "source": "codex exec", "verdict": verdict,
            "summary": answer["summary"], "limits": answer["limits"],
            "checked_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "aggregate": True, "corrections": list(corrections),
            "evidence": {"batches": len(evidence["batches"]), "batch_count": evidence["batch_count"],
                         "fits": len(evidence["fits"]), "fit_count": evidence["fit_count"]}}


def review_chunk(catalog, codex, jobs, rows):
    answers = codex.confirm(rows)
    corrections, followups = {}, []
    for row in rows:
        key = row["key"]
        answer = answers.get(key) or {}
        actions = answer.get("actions", [])
        if not actions:
            continue
        ident, version, _ = jobs[key]
        record = catalog.detail(ident, version)
        if record is None:
            continue
        seen = set()
        chosen = []
        for action in actions:
            signature = tuple(action.get(field) for field in ("ref", "observable", "protocol"))
            if signature not in seen:
                seen.add(signature)
                chosen.append(correction(record["report"], action))
        if chosen:
            corrections[key] = chosen
            followups.append({"key": key, "name": row["name"], "status": row["status"],
                              "first_review": {field: answer.get(field) for field in ("summary", "limits", "verdict")},
                              "corrections": [correction_summary(item) for item in chosen]})
    if not followups:
        return answers, corrections, ""
    try:
        finalized = codex.confirm_corrections(followups)
        issue = ""
    except (KeyError, TypeError, ValueError, OSError, RuntimeError, TimeoutExpired) as error:
        finalized = {}
        issue = f"补算判读 · {type(error).__name__}: {error}"
    answers = {key: value for key, value in answers.items() if key not in corrections}
    answers.update({key: value for key, value in finalized.items() if key in corrections})
    return answers, corrections, issue


def confirm_catalog(catalog, codex, earliest="", emit=lambda _message: None, *, workers=6,
                    only_day="", run_prefix="", run_ids=None):
    """Check each result version separately, including within batched CLI calls."""
    with catalog.path.with_suffix(".codex.lock").open("a+b") as lock:
        if os.name == "posix":
            import fcntl

            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                emit("等待上一批 Codex 复核完成")
                fcntl.flock(lock, fcntl.LOCK_EX)
        return _confirm_catalog(catalog, codex, earliest, emit, workers, only_day, run_prefix, run_ids)


def _confirm_catalog(catalog, codex, earliest, emit, workers, only_day, run_prefix, run_ids):
    jobs = {}
    chunks = []
    chunk = []
    size = 0
    pending = catalog.pending_confirmation(earliest, CONFIRMATION_REVISION, only_day=only_day,
                                           run_prefix=run_prefix, run_ids=run_ids)
    for ident, name, version, stored, report in pending:
        key = f"{ident}:{version}"
        row = evidence_for(key, name, report)
        length = len(encode(row))
        if chunk and (len(chunk) >= 24 or size + length > 22000):
            chunks.append(chunk)
            chunk, size = [], 0
        size += length
        chunk.append(row)
        jobs[key] = (ident, version, sha256(stored.encode()).digest())
    if chunk:
        chunks.append(chunk)
    total = len(jobs)
    verdicts = Counter()
    correction_counts = Counter()
    errors = []
    if total:
        emit(f"Codex · 逐条确认 0/{total}")
    with ThreadPoolExecutor(max_workers=workers) as executor:
        active = {executor.submit(review_chunk, catalog, codex, jobs, rows): rows for rows in chunks}
        for future in as_completed(active):
            if future.cancelled():
                continue
            try:
                answers, corrections, issue = future.result()
            except (KeyError, TypeError, ValueError, OSError, RuntimeError, TimeoutExpired) as error:
                errors.append(f"{type(error).__name__}: {error}")
                emit(f"Codex · 有批次需重试 · 已确认 {sum(verdicts.values())}/{total}")
                if quota_error(str(error)):
                    for waiting in active:
                        waiting.cancel()
                continue
            if issue:
                errors.append(issue)
                if quota_error(issue):
                    for waiting in active:
                        waiting.cancel()
            missing = 0
            for row in active[future]:
                key = row["key"]
                confirmation = confirmation_record(answers.get(key), row, corrections.get(key, ()))
                if confirmation is None:
                    missing += 1
                elif catalog.add_confirmation(*jobs[key], confirmation):
                    verdicts[confirmation["verdict"]] += 1
                    correction_counts.update(item["status"] for item in confirmation["corrections"])
            if missing:
                errors.append(f"Codex 缺少 {missing} 条有效确认。")
            emit(f"Codex · 已确认 {sum(verdicts.values())}/{total}")
    return {"confirmed": sum(verdicts.values()), "pending": total - sum(verdicts.values()),
            "verdicts": dict(verdicts), "corrections": dict(correction_counts), "errors": errors}


def quota_error(message):
    text = message.lower()
    return any(fragment in text for fragment in ("usage limit", "usage_limit_reached", "insufficient_quota"))
