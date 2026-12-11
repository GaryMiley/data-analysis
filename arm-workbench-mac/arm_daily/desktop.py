"""Native desktop host for the local workbench."""

from contextlib import contextmanager
import os
import sys
from threading import Thread
from urllib.parse import urlsplit

from werkzeug.serving import WSGIRequestHandler, make_server

from arm_daily.web import make_app


def is_workbench_url(origin, url):
    base, target = urlsplit(origin), urlsplit(url)
    return (base.scheme, base.netloc) == (target.scheme, target.netloc)


@contextmanager
def local_service(catalog, root, use_codex=True):
    class DesktopRequestHandler(WSGIRequestHandler):
        def log_request(self, code="-", size="-"):
            pass

    backend = make_app(catalog, root, use_codex, finish_jobs_on_exit=True)
    with make_server("127.0.0.1", 0, backend, threaded=True, request_handler=DesktopRequestHandler) as server:
        worker = Thread(target=server.serve_forever, name="ARM desktop service", daemon=True)
        worker.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}"
        finally:
            server.shutdown()
            worker.join()


def open_workbench(catalog, root, use_codex=True):
    if sys.platform == "win32":
        os.environ.setdefault("QT_OPENGL", "software")
        os.environ.setdefault(
            "QTWEBENGINE_CHROMIUM_FLAGS",
            "--disable-gpu --disable-gpu-compositing --disable-vulkan --use-angle=swiftshader",
        )

    from PySide6.QtCore import QUrl
    from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings
    from PySide6.QtWebEngineWidgets import QWebEngineView
    from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox
    from pathlib import Path

    app = QApplication(sys.argv[:1])
    app.setApplicationName("ARM 实验分析")
    with local_service(catalog, root, use_codex) as origin:
        class WorkbenchPage(QWebEnginePage):
            def acceptNavigationRequest(self, url, navigation_type, is_main_frame):
                return is_workbench_url(origin, url.toString())

            def createWindow(self, window_type):
                return None

        window = QMainWindow()
        window.setWindowTitle("ARM 实验分析")
        window.resize(1440, 900)
        window.setMinimumSize(800, 560)

        view = QWebEngineView(window)
        page = WorkbenchPage(view)
        page.settings().setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows, False)
        view.setPage(page)
        def save_download(job):
            proposed = Path.home() / "Downloads" / job.downloadFileName()
            filename, _ = QFileDialog.getSaveFileName(window, "导出结果", str(proposed), "实验结果 (*.zip)")
            if filename:
                output = Path(filename)
                job.setDownloadDirectory(str(output.parent))
                job.setDownloadFileName(output.name)
                job.accept()
            else:
                job.cancel()
        page.profile().downloadRequested.connect(save_download)
        window.setCentralWidget(view)

        def alert_on_error(loaded):
            if not loaded:
                QMessageBox.critical(window, "ARM 实验分析", "工作台界面加载失败。")

        view.loadFinished.connect(alert_on_error)
        window.show()
        view.load(QUrl(origin + "/"))
        return app.exec()
