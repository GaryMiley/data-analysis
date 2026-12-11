"""Codex proposes experiments and analysis methods from bounded evidence."""

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from arm_daily.adaptive import analysis_protocol
from arm_daily.analysis import apply_analysis
from arm_daily.store import encode


KINDS = ["timing", "scan", "circuit", "gate_characterization", "gate_optimization", "calibration", "unresolved"]
METHODS = ["statistics", "oscillation", "best_observed"]
METRICS = ["none", "loading", "survival", "bright_1", "ends", "parity"]


def object_schema(fields):
    return {"type": "object", "properties": fields, "required": list(fields), "additionalProperties": False}


TEXT = {"type": "string"}
INT = {"type": "integer"}
STRINGS = {"type": "array", "items": TEXT}
ENTRY = object_schema({
    "key": TEXT, "kind": {"type": "string", "enum": KINDS},
    "method": {"type": "string", "enum": METHODS}, "metric": {"type": "string", "enum": METRICS},
    "interpretation": TEXT, "evidence": STRINGS, "limitations": STRINGS,
    "circuit": {"type": "array", "items": object_schema({
        "stage": TEXT, "operation": TEXT, "role": {"type": "string", "enum": [
            "gate", "mid_measurement", "final_measurement", "preparation", "trigger", "unknown"]}})},
    "exclude_channels": {"type": "array", "items": INT},
    "select_readouts": {"type": "array", "items": INT},
})
SCHEMA = object_schema({"entries": {"type": "array", "items": ENTRY}})
PROMPT = """分析 JSON 中列出的 ARM 实验依据，以中文返回每个 key 的结构化分析指导。
以扫描实际变量、已启用 FPGA 阶段、读出方式和现存指标为主，名称仅作线索。
相同结构的多次实验可共用分析指导。输入只含有界摘要，请勿访问外部文件、使用工具或生成代码。
区分参数扫描、门寻优、门表征、量子线路和阈值标定。扫描和线路可能同时存在。
列出可从明确程序阶段判断的线路操作。不能把所有 BZ 触发都解释为量子测量。
电路 stage 必须是输入 stages 中的原名。无法证实中途测量或末端状态时标 trigger 或 unknown。
默认保留每个扫描点、读出、分组及通道的可验证数据，合并只在定义一致时进行。
有同期联合计数时，双比特同屏提供 P00/P01/P10/P11 和有效分母，奇偶性按 P00+P11-P01-P10。
根据实际扫描轴区分 Rabi 驱动时长、Ramsey 自由演化、Hahn echo 与分析相位扫描。
Rabi 优先解释经核实的亮态或联合布居振荡，给出可标定的周期与相关限制。
Ramsey 优先用态布居或内部读出条纹解释频率、相位和有证据的衰减包络。区分 Ramsey 与回波衰减。
Parity oscillation 使用联合奇偶性，存活率仅作损失诊断。只在角度已标定时才用分析相位谐波。
缺少与奇偶曲线配套的独立布居、基底或其他校准时，不推断门或 Bell/GHZ 保真度。
如果自动分析给出协议，说明采用的观测量、可解释的物理参数和适用条件，避免只建议存活率。
方法 statistics 用于常规统计；oscillation 只用于证据支持的已测一维振荡；
best_observed 仅用于优化指标已明确的测量比较，不能用代理指标声称门保真度。
不能虚构数值、测量语义、缺失轴或未知通道。正常批处理的 exclude_channels 必须为空。
正常批处理的 select_readouts 也须为空。同结构的指导只讨论工作流，不能推断特定脉冲角度或量子比特映射。
如有复核意见，只在用户明确要求排除现有通道时给出 exclude_channels，或明确选用某已验证的读出编号时给出 select_readouts。其他要求说明可执行范围。
每项 interpretation 限两句话，evidence 与 limitations 各至多三条。"""


def signature(name, report):
    plan = report["plan"]
    families = [row["metric"] for batch in report["batches"][:1] for row in batch["collective"]]
    evidence = {"status": report["status"], "kind": report["kind"],
                "axes": [{"name": ax["name"], "unit": ax.get("unit"), "bindings": ax.get("bindings", [])} for ax in plan["axes"]],
                "stages": plan.get("stages", []), "readout": report.get("readout"), "metrics": sorted(set(families)),
                "group_sizes": sorted(set(map(len, report["groups"].values())))}
    evidence["protocols"] = [protocol for ax in plan["axes"]
                             if (protocol := analysis_protocol(report, ax["name"]))]
    # Controller summaries, saved calibration, and unsupported data can share their general rubric.
    return sha256(encode(evidence).encode()).hexdigest()[:12], evidence


def codex_binary():
    candidate = os.getenv("ARM_CODEX_EXECUTABLE") or shutil.which("codex")
    if candidate:
        return candidate
    for applications in (Path("/Applications"), Path.home() / "Applications"):
        cmd = applications / "ChatGPT.app/Contents/Resources/codex-cli/CodexCLI.app/Contents/MacOS/codex"
        if cmd.is_file() and os.access(cmd, os.X_OK):
            return str(cmd)
    return None


class Codex:
    def __init__(self, binary=None, timeout=160):
        self.binary = binary or codex_binary()
        self.timeout = timeout

    def _run(self, evidence, prompt, result_schema):
        if not self.binary:
            raise RuntimeError("未找到 Codex CLI。")
        with TemporaryDirectory(prefix="arm-codex-") as folder:
            directory = Path(folder)
            schema = directory / "schema.json"
            output = directory / "answer.json"
            schema.write_text(encode(result_schema), encoding="utf-8")
            command = [self.binary, "exec", "--skip-git-repo-check", "--ignore-user-config", "--ephemeral",
                       "--sandbox", "read-only", "--color", "never", "-c", 'approval_policy="never"',
                       "-c", 'model_reasoning_effort="high"',
                       "-c", 'model_provider="arm_https"',
                       "-c", ('model_providers.arm_https={name="ARM HTTPS",'
                              'base_url="https://chatgpt.com/backend-api/codex",requires_openai_auth=true,'
                              'wire_api="responses",supports_websockets=false}'),
                       "--output-schema", str(schema), "--output-last-message", str(output), "-"]
            try:
                completed = subprocess.run(command, input=prompt + "\n\n输入 JSON\n" + encode(evidence),
                                           encoding="utf-8", errors="replace", cwd=directory, capture_output=True,
                                           timeout=self.timeout, check=False)
            except subprocess.TimeoutExpired as error:
                raise RuntimeError("Codex 响应超时，可以重试。已保存的本地结果仍可使用。") from error
            if completed.returncode or not output.is_file():
                diagnostic = [line for line in completed.stderr.splitlines() if
                              line.startswith(("ERROR:", "Error:", "error:"))]
                raise RuntimeError(diagnostic[-1][:350] if diagnostic else f"Codex 退出码 {completed.returncode}。")
            return json.loads(output.read_text(encoding="utf-8"))["entries"]

    def ask(self, evidence):
        entries = self._run(evidence, PROMPT, SCHEMA)
        return self._check_interpretations(evidence, entries)

    def confirm(self, evidence):
        from arm_daily.confirmation import PROMPT as confirmation_prompt, SCHEMA as confirmation_schema

        entries = self._run(evidence, confirmation_prompt, confirmation_schema)
        return {entry["key"]: entry for entry in entries}

    def confirm_corrections(self, evidence):
        from arm_daily.confirmation import CORRECTION_PROMPT, CORRECTION_SCHEMA

        entries = self._run(evidence, CORRECTION_PROMPT, CORRECTION_SCHEMA)
        return {entry["key"]: entry for entry in entries}

    @staticmethod
    def _check_interpretations(evidence, entries):
        expected = {row["key"]: row for row in evidence}
        checked = {}
        for entry in entries:
            if entry["key"] not in expected or entry["kind"] not in KINDS or entry["method"] not in METHODS:
                continue
            original = expected[entry["key"]]
            entry["circuit"] = [
                {"stage": operation["stage"], "operation": operation["stage"],
                 "role": operation["role"] if operation["role"] in {"preparation", "trigger"} else "unknown"}
                for operation in entry["circuit"] if operation["stage"] in original.get("stages", [])]
            checked[entry["key"]] = entry
        return checked


def enrich_catalog(catalog, codex, earliest="", emit=lambda _message: None):
    recipes = {}
    jobs = defaultdict(list)
    for ident, name, version, report in catalog.unresolved(earliest):
        key, evidence = signature(name, report)
        recipes.setdefault(key, evidence | {"key": key})
        jobs[key].append((ident, version))
    if not recipes:
        return {"recipes": 0, "interpreted": 0, "errors": []}
    evidence = list(recipes.values())
    chunks = [evidence[i:i + 11] for i in range(0, len(evidence), 11)]
    result = {"recipes": len(recipes), "interpreted": 0, "errors": []}
    emit(f"Codex · {len(recipes)} 种实验结构 · {sum(map(len, jobs.values()))} 条记录")
    with ThreadPoolExecutor(max_workers=4) as executor:
        ordered = {executor.submit(codex.ask, chunk): chunk for chunk in chunks}
        for future in as_completed(ordered):
            try:
                answers = future.result()
                missing = [row["key"] for row in ordered[future] if row["key"] not in answers]
                if missing:
                    result["errors"].append(f"Codex 缺少 {len(missing)} 条结构化判断。")
                for key, interpretation in answers.items():
                    for run_id, version in jobs[key]:
                        report = catalog.detail(run_id, version)["report"]
                        apply_analysis(report, interpretation | {"signature": key, "source": "codex exec"})
                        catalog.annotate(run_id, version, report)
                        result["interpreted"] += 1
            except (KeyError, TypeError, ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
                result["errors"].append(f"{type(error).__name__}: {error}")
                emit(f"Codex · {result['errors'][-1]}")
            else:
                emit(f"Codex · 已保存 {result['interpreted']} 条判读")
    return result


def review(catalog, codex, ident, version, note):
    from arm_daily.confirmation import confirmation_record, evidence_for

    data = catalog.detail(ident, version, include_snapshot=True)
    if data is None:
        raise ValueError("结果版本不存在。")
    report = data["report"]
    key, evidence = signature(data["name"], report)
    results = []
    for batch in report["batches"][:7]:
        rows = []
        for row in batch["collective"][:12]:
            observed = [value for value in (row.get("value") or row.get("parity") or []) if value is not None]
            rows.append({"label": row["label"], "metric": row["metric"], "readout": row.get("readout"),
                         "effective_count": sum(row["shots"]), "range": [min(observed), max(observed)] if observed else [],
                         "series_preview": observed[:5]})
        results.append({"batch": batch["id"], "results": rows})
    evidence.update(key=key, review=note, version=version, channels=report["channels"],
                    groups=report["groups"], previous=report.get("interpretation"),
                    warning=report["warnings"][:10], measured=results)
    answer = codex.ask([evidence]).get(key)
    if not answer:
        raise ValueError("Codex 没有返回对应实验的复核结果。")
    excluded = set(answer.get("exclude_channels", ())) & set(report["channels"])
    if excluded:
        from arm_daily.analysis import filter_channels

        filter_channels(report, excluded)
    available = {row["readout"] for batch in report["batches"] for category in ("groups", "collective")
                 for row in batch[category] if "readout" in row}
    readouts = set(answer.get("select_readouts", ())) & available
    if readouts:
        report.pop("adaptive", None)
        for batch in report["batches"]:
            for category in ("groups", "collective"):
                batch[category] = [row for row in batch[category] if row.get("readout") in readouts or
                                   ("readout" not in row and row["metric"] in {"loading", "survival"} | {
                                       f"bright_{index}" for index in readouts})]
            for channel in batch["channels"]:
                channel["metrics"] = {key: item for key, item in channel["metrics"].items()
                                      if not key.startswith("bright_") or int(key.split("_")[-1]) in readouts}
        report["warnings"].append(f"复核仅展示指定的量子读出 {sorted(readouts)}，仍保留装载与存活参考。")
    elif answer.get("select_readouts"):
        report["warnings"].append("复核指向的读出缺少可核对计数，保留已存档读出。")
    apply_analysis(report, answer | {"source": "codex exec", "review_of": version})
    checked = evidence_for(key, data["name"], report)
    checked["user_feedback"] = note
    confirmation = confirmation_record(codex.confirm([checked]).get(key), checked)
    if confirmation is None:
        raise ValueError("Codex 尚未确认重算结果，请重试。")
    report["confirmation"] = confirmation
    return catalog.save(data, data["fingerprint"], report, data["snapshot"], note=note)
