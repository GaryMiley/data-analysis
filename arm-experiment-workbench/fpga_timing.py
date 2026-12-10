"""Export one folded FPGA timing PNG per experiment from ZIP or RAR."""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile, ZipInfo

from fpga_catalog import INDEX_FOLDER, ArchiveCatalog, catalog_lock, compare_schedule, execution_record
from fpga_sequence import Repeat

ARCHIVE_SUFFIXES = {".zip", ".rar"}


@dataclass(frozen=True)
class ExportProgress:
    name: str
    completed: int
    total: int
    outcome: str
    destination: Path | None
    error: str = ""


def desktop():
    if os.name == "nt":
        import winreg

        key = r"Software\Microsoft\Windows\CurrentVersion\Explorer\User Shell Folders"
        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key) as folder:
                value, _ = winreg.QueryValueEx(folder, "Desktop")
                return Path(os.path.expandvars(value))
        except OSError:
            pass
    return Path.home() / "Desktop"


def display_duration(ns):
    for size, unit in ((1_000_000_000, "s"), (1_000_000, "ms"), (1_000, "µs"), (1, "ns")):
        if ns >= size:
            return f"{ns / size:.9f}".rstrip("0").rstrip(".") + f" {unit}"
    return "0 ns"


def timing_layout(parts):
    stages, loops = [], []

    def place(parts, start=0, depth=0, prefix=""):
        for index, part in enumerate(parts, 1):
            key = f"{prefix}{index}"
            if isinstance(part, Repeat):
                end = place(part.parts, start, depth + 1, key + ".")
                loops.append((start, end, depth, part))
            else:
                width = 1 + .20 * math.log10(max(1, part.duration / 100))
                end = start + width
                stages.append((start, end, part, key))
            start = end
        return start

    extent = place(parts)
    width = max(11, min(30, 3 + len(stages) * .56))
    return stages, loops, extent, width, 1.67, width - 1.67 - .48


def timing_stage_positions(parts):
    stages, _, extent, width, margin, plot_width = timing_layout(parts)
    return {key: [(margin + plot_width * a / extent) / width, (margin + plot_width * b / extent) / width]
            for a, b, _, key in stages}


def plot_timing(schedule, title, target):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.font_manager import fontManager
    from matplotlib.patches import Rectangle

    background = "#010202"
    repeat_fill = "#1a1b1b"
    guide = "#272828"
    text = "#f4f6f8"
    secondary = "#a1aab1"
    blue = "#2c67c5"
    pink = "#f28ec0"
    yellow = "#ffe15b"
    available_fonts = {font.name for font in fontManager.ttflist}
    font_family = ["DejaVu Sans"] + [
        name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "PingFang SC")
        if name in available_fonts
    ]
    stages, loops, extent, width, margin, plot_width = timing_layout(schedule.parts)
    channels = list(dict.fromkeys(pulse.channel for _, _, stage, _ in stages for pulse in stage.pulses))
    order = [
        "cooling", "repump", "dipole", "pgc", "GMC", "violet", "pump", "probe_fast",
        "Rydberg_420", "Rydberg_1013", "Rydberg_420_PSK", "Rydberg_addr",
        "microwave", "shutter_pgc_3D", "pgc_1D", "pgc_3D_mag", "BZ_trigger", "BZ_sync",
    ]
    channels = [name for name in order if name in channels] + [name for name in channels if name not in order]
    rows = {name: i for i, name in enumerate(reversed(channels))}
    chart_labels = [*rows]
    readout_row = len(rows) if "BZ_trigger" in rows else None
    if readout_row is not None:
        chart_labels.append("Readout / BZ")
    row_count = len(chart_labels)
    max_loop_depth = max((depth for _, _, depth, _ in loops), default=-1)
    trace_height = max(1.0, .26 * row_count + .2)
    stage_label_height = max(1.18, .076 * max((len(stage.name) for _, _, stage, _ in stages), default=0))
    footer_height = .80
    loop_label_height = .28 * (max_loop_depth + 1)
    duration_y = footer_height + loop_label_height + .22
    bottom = duration_y + stage_label_height
    height = bottom + trace_height + .9
    figure = Figure(figsize=(width, height), dpi=160, facecolor=background)
    FigureCanvasAgg(figure)
    chart = figure.add_axes((margin / width, bottom / height, plot_width / width, trace_height / height))
    chart.set(xlim=(0, extent), ylim=(-.47, max(.5, row_count - .42)), facecolor=background)
    chart.set_yticks(range(row_count), labels=chart_labels, fontsize=9, color=text, fontfamily=font_family)
    chart.tick_params(axis="both", length=0, pad=8, bottom=False, labelbottom=False)
    chart.spines[:].set_visible(False)
    chart.hlines(range(row_count), 0, extent, color=guide, linewidth=.8)

    for start, end, depth, block in loops:
        chart.axvspan(start, end, color=repeat_fill, alpha=1 if depth == 0 else .72, linewidth=0, zorder=0)
        top, base = max(.32, row_count - .52), -.38
        cap = min((end - start) / 5, extent * .006)
        chart.vlines((start, end), base, top, color=text, linewidth=1.15, zorder=5)
        chart.hlines((base, top, base, top), (start, start, end - cap, end - cap),
                     (start + cap, start + cap, end, end), color=text, linewidth=1.15, zorder=5)
        center = (start + end) / 2
        figure.text((margin + plot_width * center / extent) / width,
                    (footer_height + .20 + .28 * (max_loop_depth - depth)) / height,
                    f"{block.name}   {display_duration(block.one_duration)} ×{block.count} = {display_duration(block.duration)}",
                    ha="center", va="center", color=text, fontsize=9, fontfamily=font_family)

    for start, end, stage, _ in stages:
        chart.axvline(start, color=guide, linewidth=.55, zorder=1)
        for pulse in stage.pulses:
            pos = start + (end - start) * pulse.start / stage.duration
            length = (end - start) * (pulse.end - pulse.start) / stage.duration
            row = rows[pulse.channel]
            short = length / extent * plot_width * figure.dpi < 1.2
            if pulse.period:
                chart.add_patch(Rectangle((pos, row), length, .28, facecolor="none", edgecolor=yellow,
                                          hatch="////", linewidth=0, zorder=3))
            elif short:
                edge = row + (.28 if pulse.active_high else -.28)
                chart.vlines(pos, min(row, edge), max(row, edge), color=blue, linewidth=.85, zorder=3)
            else:
                lower = row if pulse.active_high else row - .28
                chart.add_patch(Rectangle((pos, lower), length, .28, color=blue, linewidth=0, zorder=3))
            if pulse.channel == "BZ_trigger" and readout_row is not None:
                if short:
                    chart.vlines(pos, readout_row, readout_row + .32, color=pink, linewidth=.85, zorder=3)
                else:
                    chart.add_patch(Rectangle((pos, readout_row), length, .32, color=pink, linewidth=0, zorder=3))
        midpoint = (start + end) / 2
        label_x = (margin + plot_width * midpoint / extent) / width
        figure.text(label_x, (bottom - .08) / height, stage.name, ha="right", va="top",
                    rotation=55, rotation_mode="anchor", fontsize=8, color=text,
                    fontfamily=font_family, parse_math=False)
        figure.text(label_x, duration_y / height, display_duration(stage.duration),
                    ha="center", va="center", fontsize=7.5, color=secondary)
    chart.axvline(extent, color=guide, linewidth=.55, zorder=1)

    figure.text(.027, 1 - .22 / height, title, va="top", fontsize=19, weight="bold", color=text,
                fontfamily=font_family, parse_math=False)
    figure.text(.028, 1 - .61 / height, "FPGA TTL  ·  Programmed timing  ·  Stage widths are schematic",
                va="top", fontsize=9.5, color=secondary)
    figure.text(.028, .43 / height, f"Sequence duration  {display_duration(schedule.duration)}",
                va="center", fontsize=11, weight="bold", color=text)
    if schedule.scan_count:
        low, high = schedule.duration_range
        parameters = ", ".join(
            f"{target.removeprefix('shared_variables.').removesuffix('.value')}={value}"
            for target, value in schedule.scan_values
        )
        figure.text(
            .028, .19 / height,
            f"Scan point {schedule.scan_index}/{schedule.scan_count}  ·  {parameters}  ·  "
            f"Duration range  {display_duration(low)} – {display_duration(high)}",
            va="center", fontsize=8.5, color=secondary,
        )
    if any(pulse.period for _, _, stage, _ in stages for pulse in stage.pulses):
        settings = sorted({(p.period, p.duty) for _, _, s, _ in stages for p in s.pulses if p.period})
        legend = ", ".join(f"{display_duration(period)} / {duty:g}%" for period, duty in settings)
        figure.text(.973, .43 / height, f"Hatched: periodic TTL  ({legend})", ha="right",
                    va="center", fontsize=8.5, color=yellow)
    figure.savefig(target, format="png")
    figure.clear()


def safe_name(name):
    # Names are copied into Windows filesystem paths.
    return (
        not re.search(r'[<>:"/\\|?*\x00-\x1f]', name)
        and name not in ("", ".", "..")
        and not name.endswith((" ", "."))
        and not re.fullmatch(r"(?i:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])", name.split(".")[0])
    )


EXPERIMENT_MARKERS = {"experiment.json", "experiment_events.jsonl"}


def experiment_member(filename):
    parts = PurePosixPath(filename.replace("\\", "/")).parts
    if len(parts) < 2 or any(not safe_name(part) for part in parts):
        return None
    name = parts[-1]
    if len(parts) >= 3 and parts[-2] == "snapshots" and name.endswith(".json"):
        return parts[:-2], name
    if name in EXPERIMENT_MARKERS:
        return parts[:-1], name
    return None


def rar_members(stream):
    # A desktop shortcut can launch Anaconda's Python without activating its environment.
    dll = Path(getattr(sys, "_MEIPASS", sys.base_prefix)) / "Library" / "bin" / "archive.dll"
    local_dll = os.name == "nt" and dll.is_file()
    temporary_path = local_dll and "LIBARCHIVE" not in os.environ
    if temporary_path:
        os.environ["LIBARCHIVE"] = str(dll)
    try:
        with os.add_dll_directory(str(dll.parent)) if local_dll else nullcontext():
            from libarchive import stream_reader
            from libarchive.exception import ArchiveError
    except (ImportError, OSError, TypeError) as error:
        raise ValueError("无法加载 RAR 读取组件 libarchive。") from error
    finally:
        if temporary_path:
            os.environ.pop("LIBARCHIVE", None)

    try:
        with stream_reader(stream) as archive:
            for entry in archive:
                if not entry.isreg:
                    continue
                location = experiment_member(entry.pathname)
                if location:
                    parts, name = location
                    data = b"" if name == "experiment.json" else b"".join(entry.get_blocks())
                    yield parts, name, data
    except ArchiveError as error:
        raise ValueError(f"无法读取 RAR 压缩包。{error}") from error


@contextmanager
def open_experiments(archive_path):
    experiments = defaultdict(dict)
    suffix = archive_path.suffix.lower()
    if suffix == ".rar":
        with archive_path.open("rb") as stream:
            for parts, name, data in rar_members(stream):
                experiments[parts][name] = data
        yield experiments, bytes
    elif suffix == ".zip":
        with ZipFile(archive_path) as archive:
            for member in archive.infolist():
                if member.is_dir():
                    continue
                location = experiment_member(member.filename)
                if location:
                    parts, name = location
                    experiments[parts][name] = member
                elif safe_name(member.filename) and Path(member.filename).suffix.lower() == ".rar":
                    with archive.open(member) as stream:
                        for parts, name, data in rar_members(stream):
                            experiments[parts].setdefault(name, data)

            def read_member(member):
                return archive.read(member) if isinstance(member, ZipInfo) else member

            yield experiments, read_member
    else:
        raise ValueError("请选择 ZIP 或 RAR 压缩包。")


def select_snapshot(read_member, files):
    snapshots = {name: item for name, item in files.items() if name not in EXPERIMENT_MARKERS}
    if len(snapshots) == 1:
        return next(iter(snapshots.values()))
    if not snapshots:
        raise ValueError("No snapshot in snapshots/")
    event_file = files.get("experiment_events.jsonl")
    if event_file:
        events = [json.loads(line) for line in read_member(event_file).decode("utf-8-sig").splitlines() if line.strip()]
        accepted = []
        pending = None
        for event in events:
            if event.get("kind") == "sequence_planned":
                pending = event.get("snapshot_id")
            elif event.get("kind") in ("sequence_accepted", "sequence_observed") and pending:
                accepted.append(pending)
        for snapshot_id in reversed(accepted):
            match = snapshots.get(f"{snapshot_id}.json")
            if match is not None:
                return match
    raise ValueError("Multiple snapshots without an accepted sequence to identify the timing")


def date_folder(parts, archive_path):
    for parent in reversed(parts[:-1]):
        if re.fullmatch(r"\d{8}", parent):
            return parent
    date = re.match(r"^(\d{8})_", parts[-1])
    if date:
        return date[1]
    if safe_name(archive_path.stem):
        return archive_path.stem
    raise ValueError(f"Cannot determine day folder for {parts[-1]}")


def write_new_png(schedule, name, destination):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=".timing-", suffix=".png.tmp", dir=destination.parent, delete=False) as pending:
        temporary = Path(pending.name)
    try:
        plot_timing(schedule, name, temporary)
        # Publish atomically and preserve a file published by another process in the meantime.
        if os.name == "nt":
            temporary.rename(destination)
        else:
            os.link(temporary, destination)
        return True
    except FileExistsError:
        return False
    finally:
        temporary.unlink(missing_ok=True)


def export_archive(archive_path, output, on_progress=None):
    counts = Counter()
    comparisons = {}
    with open_experiments(archive_path) as (experiments, read_member):
        if not experiments:
            raise ValueError("压缩包内没有可识别的实验目录。")
        with catalog_lock(output / INDEX_FOLDER):
            catalog = ArchiveCatalog(output, archive_path)
            for completed, (parts, members) in enumerate(sorted(experiments.items()), 1):
                name = parts[-1]
                destination = None
                error_text = ""
                try:
                    day = date_folder(parts, archive_path)
                    source = select_snapshot(read_member, members)
                    raw = read_member(source)
                    if raw not in comparisons:
                        comparisons[raw] = compare_schedule(json.loads(raw))
                    schedule, family, exact = comparisons[raw]
                    events = members.get("experiment_events.jsonl")
                    record = execution_record(parts, schedule, exact, read_member(events) if events else b"")
                    outcome, destination = catalog.record(
                        day, family, record, lambda path: write_new_png(schedule, name, path)
                    )
                except (OSError, BadZipFile, SyntaxError, ValueError, LookupError, TypeError, ArithmeticError) as error:
                    outcome = "failed"
                    error_text = str(error)
                counts[outcome] += 1
                if on_progress is not None:
                    on_progress(ExportProgress(name, completed, len(experiments), outcome, destination, error_text))
                elif outcome == "created":
                    print(f"Created  {destination}")
                elif outcome == "merged":
                    print(f"Merged   {name} -> {destination.name}")
                elif outcome == "failed":
                    print(f"Failed   {name}: {error_text}", file=sys.stderr)
            catalog.save(display_duration)
    if on_progress is None:
        print(f"Created {counts['created']}, kept {counts['kept']} existing, merged {counts['merged']}, "
              f"failed {counts['failed']}. Output: {output}")
    return int(counts["failed"] > 0)


export_zip = export_archive


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="ZIP or RAR containing the daily experiment directories")
    parser.add_argument("-o", "--output-dir", type=Path, default=desktop() / "fpga",
                        help="output root (default: Desktop/fpga)")
    args = parser.parse_args(argv)
    try:
        return export_archive(args.archive.expanduser(), args.output_dir.expanduser().absolute())
    except (OSError, BadZipFile, ValueError, ImportError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
