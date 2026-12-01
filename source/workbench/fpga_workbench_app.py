"""Launch the local React experiment analyzer in a desktop window."""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import re
import sys
import traceback

from PySide6.QtCore import QObject, QSettings, QUrl, Signal, Slot
from PySide6.QtGui import QDesktopServices
from PySide6.QtWebChannel import QWebChannel
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineSettings
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import QApplication, QFileDialog, QMainWindow, QMessageBox

from fpga_timing import desktop, safe_name
from fpga_workbench import Archive, result_points, timing
from fpga_workbench_analysis import analyze, export_bundle
from readout_plot import load_matrix


class Bridge(QObject):
    result = Signal(str, str)
    archiveChosen = Signal(str)
    dragState = Signal(bool)

    def __init__(self, window, initial_archive=None):
        super().__init__(window)
        self.window = window
        self.settings = QSettings("FPGA", "ExperimentWorkbench")
        self.executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="fpga")
        self.archive = None
        self.analysis = None
        self.initial = initial_archive
        self.output = desktop() / "fpga"

    @Slot()
    def ready(self):
        if self.initial:
            self.archiveChosen.emit(self.initial)
            self.initial = None

    @Slot()
    def chooseArchive(self):
        path, _ = QFileDialog.getOpenFileName(
            self.window, "导入实验归档", self.settings.value("archiveDir", str(Path.home())),
            "实验压缩包 (*.zip *.rar);;ZIP (*.zip);;RAR (*.rar)",
        )
        if path:
            self.archiveChosen.emit(path)

    @Slot(str)
    def chooseMatrix(self, token):
        path, _ = QFileDialog.getOpenFileName(
            self.window, "导入读出矩阵", "", "读出矩阵 (*.npy *.json *.csv *.txt)",
        )
        if not path:
            self.result.emit(token, '{"ok":true,"value":null}')
            return
        def load():
            matrix = load_matrix(path)
            if matrix.ndim != 2 or matrix.shape[0] != matrix.shape[1] or matrix.size > 64:
                raise ValueError("请选择对应 1–3 个原子的方阵。")
            return matrix.tolist()
        self.submit(token, load)

    @Slot(str, str)
    def importArchive(self, token, path):
        self.settings.setValue("archiveDir", str(Path(path).parent))
        self.submit(token, partial(self.load_archive, path))

    def load_archive(self, path):
        archive = Archive(Path(path))
        if self.archive is not None:
            self.archive.close()
        self.archive = archive
        self.analysis = None
        return archive.summary()

    @Slot(str, str, str)
    def query(self, token, command, serialized):
        def operation():
            if self.archive is None:
                raise ValueError("请先导入实验归档。")
            args = json.loads(serialized)
            run = self.archive.runs[args["run"]]
            if command == "detail":
                return run.detail()
            if command == "result_points":
                return result_points(run, args["batch"])
            if command == "timing":
                return timing(run, args)
            if command == "analyze":
                self.analysis = analyze(run, args)
                return self.analysis
            raise ValueError("无法识别的操作。")
        self.submit(token, operation)

    @Slot(str, str, str)
    def saveAnalysis(self, token, title, payload):
        self.output.mkdir(parents=True, exist_ok=True)
        destination, _ = QFileDialog.getSaveFileName(
            self.window, "导出图片与数据", str(self.output / f"{safe_name(title)} 分析.zip"),
            "分析导出 (*.zip)",
        )
        if not destination:
            self.result.emit(token, '{"ok":true,"value":null}')
            return
        self.output = Path(destination).parent

        def operation():
            if self.analysis is None:
                raise ValueError("请先运行数据分析。")
            image_data = {}
            images = json.loads(payload)
            for name, uri in images.items():
                if not re.fullmatch(r"[a-z0-9_-]{1,30}", name) or not uri.startswith("data:image/png;base64,"):
                    raise ValueError("界面图形无法导出。")
                data = base64.b64decode(uri.split(",", 1)[1], validate=True)
                if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                    raise ValueError("界面图形无法导出。")
                image_data[name] = data
            export_bundle(destination, self.analysis, image_data)
            return destination

        self.submit(token, operation)

    @Slot()
    def openOutput(self):
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(self.output)))

    def submit(self, token, operation):
        future = self.executor.submit(operation)

        def finished(result):
            try:
                payload = json.dumps({"ok": True, "value": result.result()}, ensure_ascii=False, allow_nan=False)
            except (ValueError, KeyError, OSError, RuntimeError, TypeError) as error:
                payload = json.dumps({"ok": False, "error": str(error)}, ensure_ascii=False)
            except Exception as error:
                traceback.print_exc()
                payload = json.dumps({"ok": False, "error": f"处理失败 · {error}"}, ensure_ascii=False)
            self.result.emit(token, payload)

        future.add_done_callback(finished)


class LocalPage(QWebEnginePage):
    def __init__(self, view, document):
        super().__init__(view)
        self.document = document

    def acceptNavigationRequest(self, url, navigation_type, is_main_frame):
        return url == self.document


class ArchiveView(QWebEngineView):
    archiveChosen = Signal(str)
    dragState = Signal(bool)

    @staticmethod
    def archive_path(event):
        paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
        if len(paths) == 1 and Path(paths[0]).suffix.lower() in {".zip", ".rar"}:
            return paths[0]
        return None

    def dragEnterEvent(self, event):
        if self.archive_path(event):
            event.acceptProposedAction()
            self.dragState.emit(True)
        elif event.mimeData().hasUrls():
            event.ignore()
        else:
            super().dragEnterEvent(event)

    def dragMoveEvent(self, event):
        if self.archive_path(event):
            event.acceptProposedAction()
        elif event.mimeData().hasUrls():
            event.ignore()
        else:
            super().dragMoveEvent(event)

    def dragLeaveEvent(self, event):
        self.dragState.emit(False)
        super().dragLeaveEvent(event)

    def dropEvent(self, event):
        path = self.archive_path(event)
        if path:
            event.acceptProposedAction()
            self.dragState.emit(False)
            self.archiveChosen.emit(path)
        elif event.mimeData().hasUrls():
            event.ignore()
        else:
            super().dropEvent(event)


class Workbench(QMainWindow):
    def __init__(self, assets, initial_archive=None):
        super().__init__()
        self.setWindowTitle("FPGA 实验分析")
        self.resize(1440, 900)
        self.setMinimumSize(900, 600)
        self.view = ArchiveView(self)
        self.view.setAcceptDrops(True)
        self.setCentralWidget(self.view)
        document = QUrl.fromLocalFile(str((assets / "index.html").resolve()))
        page = LocalPage(self.view, document)
        self.view.setPage(page)
        self.channel = QWebChannel(page)
        self.bridge = Bridge(self, initial_archive)
        self.view.archiveChosen.connect(self.bridge.archiveChosen)
        self.view.dragState.connect(self.bridge.dragState)
        self.channel.registerObject("workbench", self.bridge)
        page.setWebChannel(self.channel)
        settings = page.settings()
        settings.setAttribute(QWebEngineSettings.WebAttribute.LocalContentCanAccessRemoteUrls, False)
        settings.setAttribute(QWebEngineSettings.WebAttribute.JavascriptCanOpenWindows, False)
        self.view.load(document)

    def closeEvent(self, event):
        self.bridge.executor.submit(self.release_archive)
        self.bridge.executor.shutdown(wait=False)
        return super().closeEvent(event)

    def release_archive(self):
        if self.bridge.archive is not None:
            self.bridge.archive.close()


def configure_rendering():
    if sys.platform != "win32":
        return
    # The plots are SVG. Avoid the Qt/Chromium Vulkan path on Windows ARM drivers.
    os.environ.setdefault("QT_OPENGL", "software")
    os.environ.setdefault("QT_QUICK_BACKEND", "software")
    os.environ.setdefault("QSG_RHI_PREFER_SOFTWARE_RENDERER", "1")
    os.environ.setdefault(
        "QTWEBENGINE_CHROMIUM_FLAGS",
        "--disable-gpu --disable-gpu-compositing --disable-vulkan --use-angle=swiftshader "
        "--disable-features=Vulkan,DefaultANGLEVulkan,VulkanFromANGLE",
    )


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--archive")
    parser.add_argument("--assets", type=Path, default=Path(__file__).with_name("fpga_ui") / "dist")
    args = parser.parse_args(argv)
    configure_rendering()
    app = QApplication(sys.argv[:1])
    if not (args.assets / "index.html").is_file():
        QMessageBox.critical(None, "FPGA 实验分析", "缺少界面文件。请先构建前端。")
        return 1
    window = Workbench(args.assets, args.archive)
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())

