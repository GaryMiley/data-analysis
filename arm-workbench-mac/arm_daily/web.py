"""Local browser entry points for the analysis workbench."""

from datetime import date
from functools import lru_cache
from io import BytesIO
from pathlib import Path
import secrets
from threading import Lock, Thread

from flask import Flask, abort, jsonify, request, send_file

from arm_daily.__main__ import run_batch
from arm_daily.analysis import programmed_timing
from arm_daily.audit import STATE_LABELS, audit_catalog
from arm_daily.codex_bridge import Codex, codex_binary
from arm_daily.questions import ask_question
from arm_daily.reporting import bundle
from arm_daily.workflow import describe, local_request, normalize, result_evidence, revise
from fpga_sequence import read_schedule
from fpga_timing import plot_timing


def make_app(catalog, root, use_codex=True, *, finish_jobs_on_exit=False, codex_factory=None):
    app = Flask(__name__, static_folder="static", static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    root = Path(root)
    codex_available = use_codex and bool(codex_factory or codex_binary())
    codex_factory = codex_factory or Codex
    nonce = secrets.token_urlsafe(32)
    lock = Lock()
    plot_lock = Lock()
    job = {"active": False, "message": "", "error": None, "number": 0}
    preview_state = {}

    def start_job(task, message="正在读取实验"):
        with lock:
            if job["active"]:
                abort(409, "已有任务正在执行。")
            job.update(active=True, message=message, error=None, outcome=None,
                       number=job["number"] + 1)
            preview_state.clear()
        def emit(message):
            with lock:
                job["message"] = message

        def work():
            try:
                result = task(emit)
                with lock:
                    pending = (result.get("confirmation") or {}).get("pending", 0)
                    job.update(active=False, message="本地完成，部分实验待 Codex 复核" if pending else "已完成",
                               outcome=result)
            except Exception as error:
                with lock:
                    job.update(active=False, message="任务停止", error=str(error))

        Thread(target=work, daemon=not finish_jobs_on_exit).start()
        with lock:
            return jsonify(job.copy()), 202

    @app.before_request
    def protect():
        if request.host.split(":")[0] not in {"localhost", "127.0.0.1"}:
            abort(403)
        if request.method == "POST" and request.headers.get("X-ARM-Session", "") != nonce:
            abort(403)

    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(409)
    def error_message(error):
        return jsonify(error=error.description), error.code

    @app.get("/")
    def home():
        return app.send_static_file("index.html")

    @app.get("/api/catalog")
    def listing():
        return jsonify(records=catalog.list(), root=str(root), token=nonce, codex=codex_available, fit_states=STATE_LABELS)

    @app.get("/api/audit")
    def fit_audit():
        day = request.args.get("day", "")
        if day:
            try:
                day = date.fromisoformat(day).isoformat()
            except ValueError:
                abort(400, "覆盖核对日期无效。")
        return jsonify(audit_catalog(catalog, only_day=day))

    @app.get("/api/run/<ident>")
    def experiment(ident):
        result = catalog.detail(ident, request.args.get("version", type=int))
        if result is None:
            abort(404, "没有找到该结果。")
        result["summary"] = describe(result["report"])
        result["codex_review"] = catalog.latest_question(ident, result["version"])
        return jsonify(result)

    @app.get("/api/run/<ident>/evidence")
    def evidence(ident):
        version = request.args.get("version", type=int)
        data = catalog.detail(ident, version)
        if data is None:
            abort(404, "没有找到该结果版本。")
        start = request.args.get("start", 0, type=int)
        limit = request.args.get("limit", 100, type=int)
        if start < 0 or not 1 <= limit <= 200:
            abort(400, "证据页范围无效。")
        try:
            return jsonify(result_evidence(data["report"], request.args.get("ref"), start, limit))
        except ValueError as error:
            abort(400, str(error))

    @app.get("/api/run/<ident>/export")
    def export(ident):
        data = catalog.detail(ident, request.args.get("version", type=int))
        if data is None:
            abort(404, "没有找到该结果版本。")
        if answer := catalog.latest_question(ident, data["version"]):
            data["report"]["codex_review"] = answer
        with plot_lock:
            output = bundle(data)
        return send_file(BytesIO(output), mimetype="application/zip", as_attachment=True,
                         download_name=f"ARM-{data['id']}-v{data['version']}.zip")

    def timing_input(ident, version, point):
        data = catalog.detail(ident, version, include_snapshot=True)
        if not data or not data["snapshot"]:
            abort(404, "没有可重建的 FPGA 快照。")
        if point < 0 or point >= max(1, len(data["report"]["plan"]["points"])):
            abort(400, "扫描点超出范围。")
        return data

    @app.get("/api/run/<ident>/timing")
    def timing(ident):
        point = request.args.get("point", 0, type=int)
        data = timing_input(ident, request.args.get("version", type=int), point)
        try:
            return jsonify(programmed_timing(data["snapshot"], point))
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as error:
            abort(400, str(error))

    @lru_cache(maxsize=48)
    def draw_timing(ident, version, point):
        data = timing_input(ident, version, point)
        return graph(data["snapshot"], data["name"], point)

    def graph(snapshot, title, point):
        stream = BytesIO()
        schedule = read_schedule(snapshot, point)
        with plot_lock:
            plot_timing(schedule, title, stream)
        return stream.getvalue()

    @app.get("/api/run/<ident>/timing.png")
    def timing_png(ident):
        version = request.args.get("version", type=int)
        point = request.args.get("point", 0, type=int)
        try:
            image = draw_timing(ident, version, point) if version is not None else (
                draw_timing(ident, timing_input(ident, None, point)["version"], point))
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as error:
            abort(400, str(error))
        return send_file(BytesIO(image), mimetype="image/png", max_age=86400)

    @app.get("/api/job")
    def status():
        with lock:
            return jsonify(job | {"preflight": {"name": preview_state["name"],
                          "axes": preview_state["plan"]["axes"],
                          "points": len(preview_state["plan"]["points"])} if job["active"] and preview_state else None})

    @app.get("/api/job/preflight")
    def current_preflight():
        with lock:
            entry = dict(preview_state)
        if not entry:
            abort(404, "暂无分析前预览。")
        timing = None
        try:
            if entry["snapshot"]:
                timing = programmed_timing(entry["snapshot"])
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError):
            pass
        return jsonify(name=entry["name"], plan=entry["plan"], timing=timing)

    @app.get("/api/job/preflight/timing.png")
    def preflight_png():
        with lock:
            entry = dict(preview_state)
        if not entry.get("snapshot"):
            abort(404, "暂无可重建的 FPGA 快照。")
        try:
            image = graph(entry["snapshot"], entry["name"], 0)
        except (ValueError, KeyError, TypeError, IndexError, ArithmeticError) as error:
            abort(400, str(error))
        return send_file(BytesIO(image), mimetype="image/png")

    @app.post("/api/process")
    def process():
        data = request.get_json()
        start = data.get("start", "")
        selected = Path(data.get("root") or root)
        try:
            if start:
                date.fromisoformat(start)
            if not (selected.is_dir() or selected.is_file() and selected.suffix.lower() in {".zip", ".rar"}):
                raise ValueError("请选择现有的数据目录、ZIP 或 RAR 归档。")
        except (OSError, TypeError, ValueError) as error:
            abort(400, str(error))
        def preview(item):
            with lock:
                preview_state.update(item)

        def process_batch(emit):
            outcome = run_batch(catalog, selected, start, codex_available, emit, preview, codex_factory=codex_factory)
            if use_codex and not codex_available:
                outcome["codex_unavailable"] = True
            return outcome

        return start_job(process_batch)

    @app.post("/api/run/<ident>/review")
    def review(ident):
        payload = request.get_json() or {}
        note, version = payload.get("note", ""), payload.get("version")
        if not isinstance(note, str) or len(note) > 4000 or type(version) is not int:
            abort(400, "请选择结果版本，意见最多 4000 字。")
        note = note.strip()
        data = catalog.detail(ident, version, include_snapshot=True)
        if data is None:
            abort(404, "没有找到该结果版本。")
        options = payload.get("options") if "options" in payload else local_request(note)
        if options is not None:
            try:
                normalize(data["report"], options)
            except ValueError as error:
                abort(400, str(error))
            def recalculate(emit):
                revision = revise(catalog, data, options, note)
                return {"review_id": ident, "version": revision, "message": f"已保存本地复算 v{revision}"}
            return start_job(recalculate, "正在本地复算")
        if not note:
            abort(400, "请输入问题，或选择一项复算条件。")
        if not codex_available:
            abort(409, "未检测到 Codex。可用下方的本地复算选项，或输入「只看第2次读出」。")
        def answer(emit):
            codex = codex_factory()
            result = ask_question(codex, data, note)
            catalog.add_question(ident, version, result)
            return {"review_id": ident, "version": version, "message": "已保存 Codex 复核意见"}
        return start_job(answer, "Codex 正在选取并复核证据")

    return app
