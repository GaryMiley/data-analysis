"""Launch the ARM workbench or run a folder batch."""

import argparse
import os
import sys
from collections import Counter
from pathlib import Path
from threading import Timer
import webbrowser

from arm_daily.adaptive import upgrade_archive
from arm_daily.audit import audit_catalog
from arm_daily.codex_bridge import Codex, enrich_catalog
from arm_daily.confirmation import confirm_catalog
from arm_daily.pipeline import process_folder
from arm_daily.store import Catalog, encode


if sys.platform == "darwin":
    configured_root = os.environ.get("ARM_DATA_ROOT")
    if configured_root:
        DEFAULT_ROOT = Path(configured_root)
    else:
        mounted_data = [folder for folder in Path("/Volumes").glob("*/GHZ/data") if folder.is_dir()]
        DEFAULT_ROOT = mounted_data[0] if len(mounted_data) == 1 else Path.home()
    DEFAULT_OUTPUT = Path(os.environ.get("ARM_OUTPUT", str(Path.home() / "Library/Application Support/ARM Workbench")))
else:
    DEFAULT_ROOT = Path(os.environ.get("ARM_DATA_ROOT", r"D:\arm\data"))
    DEFAULT_OUTPUT = Path(os.environ.get("ARM_OUTPUT", str(Path(__file__).resolve().parent.parent / "results/arm_daily")))


def run_batch(catalog, root, start="", use_codex=True, emit=print, preview=lambda _record: None, *, codex_factory=Codex):
    outcome = process_folder(catalog, root, start, emit, preview)
    outcome["fit_backfill"] = upgrade_archive(catalog, start, emit)
    if use_codex:
        run_ids = {ident for source in outcome["sources"] for ident in source["run_ids"]}
        outcome["confirmation"] = confirm_catalog(catalog, codex_factory(), start, emit, run_ids=run_ids)
    outcome["coverage"] = dict(Counter(item["status"] for item in catalog.list()))
    outcome["fit_audit"] = audit_catalog(catalog, start)
    inventory = Counter()
    for source in outcome["sources"]:
        if source["inventory"] is None:
            inventory["unreadable_sources"] += 1
        elif source["start"] == start:
            inventory.update(source["inventory"])
        else:
            inventory["wider_scope_sources"] += 1
    outcome["inventory"] = dict(inventory)
    path = catalog.path.parent / "batch-report.json"
    temporary = path.with_suffix(".tmp")
    temporary.write_text(encode(outcome), encoding="utf-8")
    temporary.replace(path)
    return outcome


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("mode", nargs="?", choices=("desktop", "serve", "batch", "interpret", "reanalyze", "confirm", "audit"),
                     default="desktop")
    cli.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    cli.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    cli.add_argument("--start", default="")
    cli.add_argument("--day", default="", help="指定日期，用于 audit 或 confirm")
    cli.add_argument("--run", default="", help="实验名前缀，用于 reanalyze 或 confirm")
    cli.add_argument("--destructive-fringes", action="store_true", help="补算破坏性读出中的 Ramsey / Echo 条纹")
    cli.add_argument("--no-codex", action="store_true")
    cli.add_argument("--port", default=8765, type=int)
    cli.add_argument("--no-browser", action="store_true")
    args = cli.parse_args()
    emit = lambda line: print(line, flush=True)
    catalog = Catalog(args.output / "archive.sqlite3")
    if args.mode == "batch":
        outcome = run_batch(catalog, args.root, args.start, not args.no_codex, emit)
        emit(encode({key: value if key != "fit_audit" else value["records"]
                     for key, value in outcome.items() if key != "sources"}))
    elif args.mode == "interpret":
        emit(encode(enrich_catalog(catalog, Codex(), args.start, emit)))
    elif args.mode == "confirm":
        outcome = confirm_catalog(catalog, Codex(), args.start, emit, only_day=args.day, run_prefix=args.run)
        emit(encode(outcome))
        return int(bool(outcome["pending"]))
    elif args.mode == "reanalyze":
        emit(encode(upgrade_archive(catalog, args.start, emit, run_prefix=args.run,
                                    destructive_only=args.destructive_fringes)))
    elif args.mode == "audit":
        outcome = audit_catalog(catalog, args.start, args.day)
        emit(encode(outcome))
        return int(bool(outcome["records"].get("pending") or outcome["records"].get("fit_error")))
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
