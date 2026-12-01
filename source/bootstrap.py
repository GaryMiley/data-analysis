"""Prepare an isolated dependency installation on the first Finder launch."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import runpy
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import sleep


TITLE = "FPGA 实验分析"
APP_SUPPORT = "FPGA Experiment Workbench"
IMPORTS = (
    "import numpy, scipy, matplotlib; "
    "from PySide6 import QtWebEngineWidgets, QtWebChannel"
)


class SetupCancelled(Exception):
    pass


def dependency_cache(root, requirements):
    return root / ("dependencies-" + hashlib.sha256(requirements.read_bytes()).hexdigest()[:16])


def dialog(message, buttons=("好",), *, progress=False):
    def literal(value):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", '" & linefeed & "') + '"'

    source = (f"display dialog {literal(message)} with title {literal(TITLE)} "
              f"buttons {{{', '.join(map(literal, buttons))}}} default button {len(buttons)}")
    command = ["/usr/bin/osascript", "-e", source]
    if progress:
        return subprocess.Popen(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    result = subprocess.run(command, capture_output=True, text=True, check=False)
    return result.stdout.strip().removeprefix("button returned:") if not result.returncode else ""


def install_dependencies(requirements, target, log):
    command = [
        sys.executable, "-I", "-m", "pip", "--isolated", "--disable-pip-version-check",
        "--no-input", "install", "--no-index", "--no-deps", "--only-binary=:all:", "--require-hashes",
        "--no-cache-dir", "--no-compile", "--target", str(target), "-r", str(requirements),
    ]
    message = "正在为 FPGA 实验分析准备依赖。\n完成后会自动打开软件。这一步只需要做一次。"
    progress = dialog(message, ("取消",), progress=True)
    try:
        with log.open("w", encoding="utf-8") as report:
            with subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=report, stderr=subprocess.STDOUT) as install:
                while install.poll() is None:
                    if progress.poll() == 0:
                        install.terminate()
                        raise SetupCancelled
                    sleep(.5)
                if install.returncode:
                    raise RuntimeError("未能下载或安装分析依赖。")
            checked = subprocess.run(
                [sys.executable, "-I", "-B", "-c", "import sys; sys.path.insert(0, sys.argv[1]); " + IMPORTS, str(target)],
                stdin=subprocess.DEVNULL, stdout=report, stderr=subprocess.STDOUT, check=False,
            )
            if checked.returncode:
                raise RuntimeError("分析依赖未能在这台 Mac 上加载。")
    finally:
        if progress.poll() is None:
            progress.terminate()
        progress.wait()


def prepare(requirements, archive, log):
    from fcntl import LOCK_EX, flock

    destination = dependency_cache(archive, requirements)
    if (destination / ".ready").is_file():
        return destination
    archive.mkdir(parents=True, exist_ok=True)
    with (archive / ".setup.lock").open("a") as gate:
        flock(gate, LOCK_EX)
        if (destination / ".ready").is_file():
            return destination
        prompt = "首次打开需联网安装 Qt 和分析依赖。组件会保存在你的用户资料库，安装完成后可离线使用。"
        if dialog(prompt, ("取消", "开始准备")) != "开始准备":
            raise SetupCancelled
        with TemporaryDirectory(prefix=".setup-", dir=archive) as local:
            pending = Path(local) / "packages"
            install_dependencies(requirements, pending, log)
            (pending / ".ready").touch()
            pending.rename(destination)
    return destination


def configure_archive():
    from ctypes import CDLL

    if "LIBARCHIVE" in os.environ:
        return
    for name in ("/usr/lib/libarchive.2.dylib", "/usr/lib/libarchive.dylib"):
        try:
            CDLL(name).archive_read_support_format_rar5
        except (OSError, AttributeError):
            continue
        os.environ["LIBARCHIVE"] = name
        break


def main():
    contents = Path(os.environ.pop("FPGA_MAC_CONTENTS"))
    cpu = os.environ.pop("FPGA_MAC_ARCH")
    resources = contents / "Resources"
    root = Path.home() / "Library"
    log = root / "Logs" / APP_SUPPORT / "首次启动.log"
    try:
        log.parent.mkdir(parents=True, exist_ok=True)
        configure_archive()
        installed = prepare(
            resources / f"requirements-{cpu}.txt", root / "Application Support" / APP_SUPPORT, log,
        )
        app = resources / "workbench"
        sys.path[:0] = [str(app), str(installed)]
        runpy.run_path(str(app / "fpga_workbench_app.py"), run_name="__main__")
    except SetupCancelled:
        return
    except Exception as error:
        message = f"{error}\n请检查网络后重新打开应用。可查看日志了解详情。"
        if dialog(message, ("关闭", "查看日志")) == "查看日志" and log.exists():
            subprocess.run(["/usr/bin/open", str(log)], check=False)


if __name__ == "__main__":
    main()

