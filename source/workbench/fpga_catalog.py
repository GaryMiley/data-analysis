"""Compare programmed sequences and keep per-archive image and execution records."""

from contextlib import contextmanager
from hashlib import sha256
from itertools import count
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from fpga_sequence import Repeat, read_schedule


INDEX_FOLDER = ".fpga-timing"
PHYSICAL_SETTINGS = (
    "board", "fpga_part", "clock_hz", "architecture", "generation_mode",
    "ttl_bit_assignments", "dac_bus_assignments", "pin_assignments",
)


def json_bytes(value):
    return json.dumps(value, separators=(",", ":"), sort_keys=True, ensure_ascii=False).encode("utf-8")


def timing_body(parts):
    body = []
    for part in parts:
        if isinstance(part, Repeat):
            body.append(("repeat", part.name, timing_body(part.parts)))
        else:
            pulses = sorted(
                (p.channel, p.start, p.end, p.active_high, p.period, p.duty, p.initial_high)
                for p in part.pulses
            )
            body.append(("stage", part.name, part.duration, pulses, part.dac_events))
    return body


def repeat_settings(parts, parents=()):
    counts = []
    for part in parts:
        if isinstance(part, Repeat):
            path = (*parents, part.name)
            counts.append(("/".join(path), part.count))
            counts.extend(repeat_settings(part.parts, path))
    return counts


def compare_schedule(snapshot):
    """Compare all compiled scan points, keeping only repeat counts out of the group key."""
    first = read_schedule(snapshot)
    project = snapshot["project"]
    hardware = project.get("hardware", {})
    scan = snapshot.get("scan", {})
    group = sha256(json_bytes((
        {key: hardware[key] for key in PHYSICAL_SETTINGS if key in hardware},
        project.get("master_loop", 0),
        scan.get("repeat_count", 0) if first.scan_count else 0,
        first.scan_count,
    )))
    counts = sha256()
    for offset in range(first.scan_count or 1):
        schedule = read_schedule(snapshot, offset) if offset else first
        group.update(json_bytes((sorted(schedule.scan_values), timing_body(schedule.parts))))
        counts.update(json_bytes((schedule.duration, repeat_settings(schedule.parts))))
    return first, group.hexdigest(), counts.hexdigest()


def execution_record(parts, schedule, exact, event_data):
    name = parts[-1]
    nt = re.match(r"^(\d{8})_(\d\d)(\d\d)(\d\d)(?!\d)", name)
    stopped = {}
    for line in event_data.splitlines():
        try:
            event = json.loads(line)
        except (ValueError, UnicodeError):
            continue
        if isinstance(event, dict) and event.get("kind") == "sequence_boundary_stop":
            stopped = event
    return {
        "source": "/".join(parts), "name": name,
        "time": ":".join(nt.groups()[1:]) if nt else "时间未记录",
        "exact": exact, "loops": repeat_settings(schedule.parts),
        "duration": schedule.duration, "duration_range": schedule.duration_range,
        "rounds": stopped.get("completed_rounds"),
        "sequences": stopped.get("completed_sequences"),
    }


@contextmanager
def catalog_lock(directory):
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "lock").open("a+b") as lock:
        lock.seek(0)
        try:
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError("该输出目录正在导入，请等当前任务结束。") from error
        yield


def write_if_changed(path, body):
    if path.is_file() and path.read_bytes() == body:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(prefix=".fpga-", suffix=".tmp", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
    try:
        temporary.write_bytes(body)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class ArchiveCatalog:
    """Stable figure ownership and execution history for one input path."""

    def __init__(self, output, archive_path):
        self.output = output
        self.archive_path = archive_path.resolve()
        index = output / INDEX_FOLDER
        key = sha256(os.path.normcase(str(self.archive_path)).encode("utf-8")).hexdigest()
        self.path = index / f"{key}.json"
        report = f"{self.archive_path.name} - 时序记录.txt"
        self.state = {"archive": str(self.archive_path), "report": report, "days": {}}
        self.allocated = set()
        reports = set()
        for file in index.glob("*.json"):
            current = json.loads(file.read_bytes())
            if file == self.path:
                self.state = current
            else:
                reports.add(current["report"].casefold())
            for day, groups in current["days"].items():
                for group in groups.values():
                    self.allocated.add((day.casefold(), group["image"].casefold()))
        if not self.path.exists() and report.casefold() in reports:
            self.state["report"] = f"{self.archive_path.name} [{key[:8]}] - 时序记录.txt"

    def available_name(self, day, name):
        for index in count():
            if index == 0:
                suffix = ""
            elif index == 1:
                suffix = f" [{self.archive_path.stem}]"
            else:
                suffix = f" [{self.archive_path.stem} {index}]"
            filename = f"{name[:180]}{suffix}.png" if suffix else f"{name}.png"
            if (day.casefold(), filename.casefold()) in self.allocated:
                continue
            if suffix and (self.output / day / filename).exists():
                continue
            return filename

    def record(self, day, family, details, write_png):
        groups = self.state["days"].setdefault(day, {})
        group = groups.get(family)
        run_key = sha256(json_bytes((details["source"], details["exact"]))).hexdigest()
        if group is not None:
            current = self.output / day / group["image"]
            if current.is_file():
                previous = group["runs"].get(run_key, {})
                for field in ("rounds", "sequences"):
                    if details[field] is None and field in previous:
                        details[field] = previous[field]
                group["runs"][run_key] = details
                return ("kept" if run_key == group["sample"] else "merged"), current

        if group is not None and run_key == group["sample"]:
            filename = group["image"]
        else:
            filename = self.available_name(day, details["name"])
        destination = self.output / day / filename
        created = not destination.is_file() and write_png(destination)
        runs = group["runs"] if group else {}
        runs[run_key] = details
        groups[family] = {"image": filename, "sample": run_key, "runs": runs}
        self.allocated.add((day.casefold(), filename.casefold()))
        return ("created" if created else "kept"), destination

    def save(self, display_duration):
        days = self.state["days"]
        if not any(days.values()):
            return
        write_if_changed(self.path, json_bytes(self.state))
        for day, groups in days.items():
            if not groups:
                continue
            filename = self.output / day / self.state["report"]
            write_if_changed(filename, self.report(day, groups, display_duration).encode("utf-8-sig"))

    def report(self, day, groups, format_duration):
        executions = sum(len(group["runs"]) for group in groups.values())
        lines = [
            f"{day} FPGA 时序记录",
            f"来源：{self.archive_path}", f"{executions} 条实验记录，{len(groups)} 张代表图。",
            "时间取自采集机的实验文件夹名。代表图上的循环次数对应标记为「代表」的那次运行。",
            "循环次数是单轮内部的配置值。完成轮数和序列数来自 FPGA 停止事件。",
        ]
        for group in sorted(groups.values(), key=lambda item: item["image"].casefold()):
            sample = group["runs"][group["sample"]]
            variants = len({row["exact"] for row in group["runs"].values()})
            lines.extend(("", group["image"], f"共 {len(group['runs'])} 次实验，{variants} 种循环次数配置"))
            for row in sorted(group["runs"].values(), key=lambda item: item["source"].casefold()):
                loops = "，".join(f"{label} ×{number}" for label, number in row["loops"]) or "无内部循环"
                total = format_duration(row["duration"])
                if row["duration_range"] and row["duration_range"][0] != row["duration_range"][1]:
                    lo, hi = row["duration_range"]
                    total += f"（扫描范围 {format_duration(lo)}–{format_duration(hi)}）"
                rounds = str(row["rounds"]) if row["rounds"] is not None else "未记录"
                sequences = str(row["sequences"]) if row["sequences"] is not None else "未记录"
                label = "代表" if row is sample else ("完全一致" if row["exact"] == sample["exact"] else "仅循环次数不同")
                lines.append(f"  {row['time']}  [{label}] {row['name']} | {loops} | 整轮时长 {total}"
                             f" | 完成轮数 {rounds} | 完成序列数 {sequences}")
        return "\n".join(lines) + "\n"
