"""Finder and CLI entry point using dependencies packaged for this build."""

import os
from pathlib import Path
import runpy
import subprocess
import sys
import traceback


def main():
    contents = Path(os.environ["FPGA_MAC_CONTENTS"])
    root = contents / "Resources"
    support = Path.home() / "Library/Application Support/ARM Workbench"
    os.environ.setdefault("MPLCONFIGDIR", str(support / "matplotlib"))
    os.environ.setdefault("LIBARCHIVE", "/usr/lib/libarchive.2.dylib")
    sys.path[:0] = [str(root / "workbench"), str(root / "dependencies")]
    try:
        runpy.run_module("arm_daily", run_name="__main__")
    except Exception:
        if len(sys.argv) > 1:
            raise
        support.mkdir(parents=True, exist_ok=True)
        log = support / "startup-error.log"
        log.write_text(traceback.format_exc(), encoding="utf-8")
        subprocess.run(["/usr/bin/osascript", "-e",
                        'display alert "ARM 实验分析启动失败" message "请查看用户资料库中 ARM Workbench 的 startup-error.log。"'],
                       check=False)
        raise


if __name__ == "__main__":
    main()
