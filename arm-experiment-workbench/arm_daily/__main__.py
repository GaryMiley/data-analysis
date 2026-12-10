"""Launch the ARM workbench or run a folder batch."""

import argparse
from collections import Counter
import os
from pathlib import Path
import sys
from threading import Timer
import webbrowser

from arm_daily.codex_bridge import Codex, enrich_catalog
from arm_daily.confirmation import confirm_catalog
from arm_daily.pipeline import process_folder
from arm_daily.store import Catalog, encode


DEFAULT_ROOT = Path(r"D:\arm\data")
DEFAULT_OUTPUT = (Path(os.environ.get("LOCALAPPDATA", Path.home())) / "ARM Experiment Workbench"
                  if getattr(sys, "frozen", False) else
                  Path(__file__).resolve().parent.parent / "results" / "arm_daily")


def run_batch(catalog, root, start="", use_codex=True, emit=print, preview=lambda _record: None):
    outcome = process_folder(catalog, root, start, emit, preview)
    if use_codex:
        codex = Codex()
        outcome["codex"] = enrich_catalog(catalog, codex, start, emit)
        outcome["confirmation"] = confirm_catalog(catalog, codex, start, emit)
    outcome["coverage"] = dict(Counter(item["status"] for item in catalog.list()))
    path = catalog.path.parent / "batch-report.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(encode(outcome), encoding="utf-8")
    temporary.replace(path)
    return outcome


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", nargs="?", choices=("desktop", "serve", "batch", "interpret", "reanalyze", "confirm"),
                     default="desktop")
    cli.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--start", default="")
    cli.add_argument("--no-codex", action="store_true")
    cli.add_argument("--port", default=8765, type=int)
    cli.add_argument("--no-browser", action="store_true")
    args = cli.parse_args()
    emit = lambda line: print(line, flush=True)
    catalog = Catalog(args.output / "archive.sqlite3")
    if args.mode == "batch":
        outcome = run_batch(catalog, args.root, args.start, not args.no_codex, emit)
        emit(encode({key: value for key, value in outcome.items() if key != "sources"}))
    elif args.mode == "interpret":
        emit(encode(enrich_catalog(catalog, Codex(), args.start, emit)))
    elif args.mode == "confirm":
        outcome = confirm_catalog(catalog, Codex(), args.start, emit)
        emit(encode(outcome))
        return int(bool(outcome["pending"]))
    elif args.mode == "reanalyze":
        from arm_daily.adaptive import upgrade_archive

        emit(encode(upgrade_archive(catalog, args.start, emit)))
    elif args.mode == "desktop":
        from arm_daily.desktop import open_workbench

        return open_workbench(catalog, args.root, not args.no_codex)
    else:
        from arm_daily.web import make_app

        if not args.no_browser:
            timer = Timer(0.7, webbrowser.open, args=(f"http://127.0.0.1:{args.port}",))
            timer.daemon = True
            timer.start()
        make_app(catalog, args.root, not args.no_codex).run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    raise SystemExit(main())
