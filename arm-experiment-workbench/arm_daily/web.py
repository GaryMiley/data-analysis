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
from arm_daily.codex_bridge import Codex, review
from fpga_sequence import read_schedule
from fpga_timing import plot_timing


def make_app(catalog, root, use_codex=True, *, finish_jobs_on_exit=False):
    app = Flask(__name__, static_folder="static", static_url_path="/assets")
    app.config["MAX_CONTENT_LENGTH"] = 64 * 1024
    root = Path(root)
    nonce = secrets.token_urlsafe(32)
    lock = Lock()
    plot_lock = Lock()
    job = {"active": False, "message": "", "error": None, "number": 0}
    preview_state = {}

    def start_job(task):
        with lock:
            if job["active"]:
                abort(409, "已有任务正在执行。")
            job.update(active=True, message="正在读取实验", error=None, outcome=None,
                       number=job["number"] + 1)
            preview_state.clear()
        def emit(message):
            with lock:
                job["message"] = message

        def work():
            try:
                result = task(emit)
                with lock:
                    job.update(active=False, message="已完成", outcome=result)
            except Exception as error:
                with lock:
                    job.update(active=False, message="任务停止", error=str(error))

        Thread(target=work, daemon=not finish_jobs_on_exit).start()
        return jsonify(job), 202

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
        return jsonify(records=catalog.list(), root=str(root), token=nonce)

    @app.get("/api/run/<ident>")
    def experiment(ident):
        result = catalog.detail(ident, request.args.get("version", type=int))
        if result is None:
            abort(404, "没有找到该结果。")
        return jsonify(result)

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
            if not selected.is_dir():
                raise ValueError("数据目录不存在。")
        except (OSError, TypeError, ValueError) as error:
            abort(400, str(error))
        def preview(item):
            with lock:
                preview_state.update(item)

        return start_job(lambda emit: run_batch(catalog, selected, start, use_codex, emit, preview))

    @app.post("/api/run/<ident>/review")
    def revise(ident):
        data = request.get_json()
        note = data.get("note", "").strip()
        version = data.get("version")
        if not note or len(note) > 4000 or not isinstance(version, int):
            abort(400, "请输入 1 至 4000 字的复核意见。")
        if not use_codex:
            abort(409, "本次启动禁用了 Codex。")
        if catalog.detail(ident, version) is None:
            abort(404, "没有找到该结果版本。")
        def task(emit):
            emit("Codex 正在复核这条实验")
            return {"review_id": ident, "version": review(catalog, Codex(), ident, version, note)}
        return start_job(task)

    return app
