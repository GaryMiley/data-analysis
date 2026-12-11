"""Account for every catalog record and every measured scan batch."""

from collections import Counter
import json

from arm_daily.adaptive import COVERAGE_BASE_REVISION, EXTENDED_SEARCH_MIN_POINTS, FIT_REVISION
from arm_daily.confirmation import CONFIRMATION_REVISION


STATE_LABELS = {
    "fitted": "拟合已生成",
    "partial_fit": "部分读出已拟合",
    "insufficient_fit": "已尝试，支持不足",
    "missing_observable": "缺少适用读出",
    "missing_axis": "编译表有扫描，实测轴待核对",
    "unknown_protocol": "扫描类型待判定",
    "review_shape": "有周期迹象，待核对",
    "pending": "尚未按当前版本分析",
    "multidimensional": "多维扫描，保留逐点数据",
    "no_scan": "定点测量",
    "no_evidence": "缺少可用统计",
    "fit_error": "拟合执行异常",
    "separate_result": "校准或控制器结果",
}

REVIEW_STATES = {"pending", "review_shape", "missing_observable", "missing_axis", "unknown_protocol",
                 "insufficient_fit", "partial_fit", "no_evidence", "multidimensional", "fit_error"}


def audit_catalog(catalog, earliest="", only_day=""):
    records = Counter()
    batches = Counter()
    issues = []
    codex_confirmed = 0
    codex_pending = []
    with catalog.connect() as db:
        rows = db.execute("""
            SELECT r.id, r.name, r.day, r.status,
                json_extract(v.report, '$.kind') kind,
                json_array_length(v.report, '$.plan.axes') plan_dimensions,
                COALESCE(json_extract(v.report, '$.fit_revision'), 0) fit_revision,
                json_extract(v.report, '$.confirmation.revision') confirmation_revision,
                json_extract(v.report, '$.fit_coverage') coverage,
                json_extract(v.report, '$.warnings[0]') warning,
                (SELECT json_group_array(json_object('batch', json_extract(b.value, '$.id'),
                    'dimensions', json_array_length(b.value, '$.axes'), 'points', json_array_length(b.value, '$.points')))
                    FROM json_each(v.report, '$.batches') b) dimensions
            FROM runs r JOIN revisions v
                ON r.id=v.id AND v.version=(SELECT MAX(version) FROM revisions WHERE id=r.id)
            WHERE r.day>=? AND (?='' OR r.day=?)
            ORDER BY r.day DESC, r.started DESC
        """, (earliest, only_day, only_day))
        for row in rows:
            if row["confirmation_revision"] == CONFIRMATION_REVISION:
                codex_confirmed += 1
            else:
                codex_pending.append({key: row[key] for key in ("id", "name", "day")})
            stored = {item["batch"]: item for item in json.loads(row["coverage"] or "[]")}
            assessed = []
            for item in json.loads(row["dimensions"]):
                dim = item["dimensions"]
                revision = row["fit_revision"]
                compatible = revision == FIT_REVISION or (revision >= COVERAGE_BASE_REVISION
                              and (dim != 1 or item["points"] < EXTENDED_SEARCH_MIN_POINTS))
                decision = stored.get(item["batch"]) if compatible else None
                if dim == 0 and row["kind"] == "statistics" and row["plan_dimensions"]:
                    decision = {"batch": item["batch"], "state": "missing_axis"}
                elif not decision:
                    decision = {"batch": item["batch"], "state": "pending" if dim == 1 else
                                "multidimensional" if dim > 1 else "no_scan"}
                assessed.append(decision)
                batches[decision["state"]] += 1
            if not assessed:
                state = ("separate_result" if row["kind"] in {"controller", "internal_calibration"}
                         and row["status"] != "needs_evidence" else "no_evidence")
                assessed = [{"state": state}]
            states = {item["state"] for item in assessed}
            records["total"] += 1
            for state in states:
                records[state] += 1
            review = [item for item in assessed if item["state"] in REVIEW_STATES]
            if review:
                entry = {"id": row["id"], "name": row["name"], "date": row["day"], "batches": review}
                if "no_evidence" in states:
                    entry["warning"] = row["warning"]
                issues.append(entry)
    return {"fit_revision": FIT_REVISION, "records": dict(records), "batches": dict(batches), "issues": issues,
            "codex": {"confirmed": codex_confirmed, "pending": codex_pending}}
