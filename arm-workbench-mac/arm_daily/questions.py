"""Use Codex to select exact catalog evidence and explain it."""

import re
import secrets

from arm_daily.codex_bridge import INT, TEXT, STRINGS, object_schema
from arm_daily.codex_corrections import correction_summary
from arm_daily.workflow import describe, result_evidence

_REQUEST = object_schema({"ref": TEXT, "start": INT, "limit": INT})
_SELECT = object_schema({"entries": {"type": "array", "items": object_schema({
    "key": TEXT, "requests": {"type": "array", "items": _REQUEST}
})}})
_ANSWER = object_schema({"entries": {"type": "array", "items": object_schema({
    "key": TEXT, "answer": TEXT, "limits": STRINGS, "evidence": STRINGS
})}})

_SELECT_PROMPT = """为用户问题选取同一实验的证据。返回一个条目并原样保留 key。
每次最多选 4 个证据窗口。每个窗口填写真实 ref、从 0 开始的点索引 start 和所需点数 limit（最多 100）。
可以选择后面的批次，优先选择与问题相关的读出、通道和观测量。仅用已给出的证据索引。
没有需要的明细时返回空 requests。不要访问文件或尝试运行工具。"""

_ANSWER_PROMPT = """用中文根据给定数据回答用户。返回一个条目，原样保留 key。
明确覆盖范围、分母和单位。证据来自同一版本，不能假设多个批次或读出已经合并。
问及条纹时同时给周期与它的倒数频率，适合时将 Hz 换算为 MHz。weak_envelope 为真时把衰减时间作为粗估，避免用于准确定标。
频率双谷报告两个中心和间距。可比较候选高斯和洛伦兹模型。区分频率设定值与经过独立校准的绝对物理频率。
用于线路的初态是实验配置中的初态。未确认具体实验模板时，只说明常规线路从 |1⟩ 开始，目标由门序决定。
只有布居时，区分目标布居、相干性、态保真度和门保真度。分清采集完成与纳入统计的试验次数。
只引用给定窗口中的完整编号（ref@start），列在 evidence 数组。不要补造数据、阈值、拟合参数或区间。
说明证据不足的具体原因。用户询问怎样复算时，描述可选操作，本步骤只回答。不要访问文件或运行工具。"""


def ask_question(codex, data, question):
    report = data["report"]
    key = secrets.token_hex(8)
    summary = describe(report)
    # Keep the catalog locally queryable. Each request supplies compact metadata and targeted windows.
    index = [
        {**{k: row.get(k) for k in ("batch", "task", "points", "observed_points", "trials")},
         "axes": [{k: axis.get(k) for k in ("name", "unit")} for axis in row["axes"]],
         "series": row["series"]} for row in summary["coverage"]
    ]
    context = {"key": key, "experiment": data["name"], "version": data["version"],
               "question": question, "status": report["status"], "acquisition": report.get("acquisition"),
               "circuit": report.get("circuit"), "limitations": summary["limitations"]}
    if review := report.get("confirmation"):
        context["codex_review"] = {field: review.get(field) for field in ("summary", "verdict", "limits")}
        context["codex_review"]["corrections"] = [correction_summary(item) for item in review.get("corrections", ())]
    requests = precise_windows(question, index)
    if requests is None:
        requests = _entry(codex._run([context | {"index": index}], _SELECT_PROMPT, _SELECT), key)["requests"]
    refs = {row["ref"] for batch in index for row in batch["series"]}
    windows = {}
    for entry in requests[:4]:
        ref, start, limit = (entry.get(field) for field in ("ref", "start", "limit"))
        if ref not in refs or type(start) is not int or type(limit) is not int or start < 0 or limit < 1:
            continue
        window = result_evidence(report, ref, start, min(limit, 100))
        if window["points"]:
            windows[f"{ref}@{start}"] = window
    numeric_summary = {k: v for k, v in summary.items() if k not in {"coverage", "primary"}}
    answer = _entry(codex._run([context | {"summary": numeric_summary, "windows": windows}],
                               _ANSWER_PROMPT, _ANSWER), key)
    return {"question": question, "answer": answer["answer"], "limits": answer["limits"],
            "fetched": [{"id": ref, "ref": row["ref"], "start": row["start"], "count": len(row["points"])}
                        for ref, row in windows.items()],
            "evidence": list(dict.fromkeys(ref for ref in answer["evidence"] if ref in windows))}


def precise_windows(question, index):
    """Explicit batch IDs and readout numbers need no model call to locate."""
    batches = [row for row in index if re.search(r"(?<![A-Za-z0-9_-])" + re.escape(row["batch"]) + r"(?![A-Za-z0-9_-])", question)]
    matches = re.findall(r"第\s*(\d+)\s*次\s*(?:读出|读取)|(?:读出|读取)\s*(\d+)", question)
    selected = {int(a or b) for a, b in matches}
    if not batches or not selected:
        return None
    series = [row for batch in batches for row in batch["series"] if row.get("readout") in selected]
    series.sort(key=lambda row: (row.get("metric") != "states", "/collective/" not in row["ref"]))
    return [{"ref": row["ref"], "start": 0, "limit": 100} for row in series[:4]]


def _entry(rows, key):
    match = next((row for row in rows if row.get("key") == key), None)
    if match is None:
        raise ValueError("Codex 没有返回对应实验版本的结果。")
    return match
