"""Read the programmed TTL schedule from an FPGA experiment snapshot."""

from __future__ import annotations

import ast
import operator
from dataclasses import dataclass


@dataclass(frozen=True)
class Pulse:
    channel: str
    start: int
    end: int
    active_high: bool = True
    period: int = 0
    duty: float = 0
    initial_high: bool = True


@dataclass(frozen=True)
class Stage:
    name: str
    duration: int
    pulses: tuple[Pulse, ...]
    dac_events: tuple[tuple[str, int, int], ...] = ()


@dataclass(frozen=True)
class Repeat:
    name: str
    count: int
    parts: tuple[Stage | Repeat, ...]

    @property
    def one_duration(self):
        return sum(part.duration for part in self.parts)

    @property
    def duration(self):
        return self.one_duration * self.count


@dataclass(frozen=True)
class Schedule:
    parts: tuple[Stage | Repeat, ...]
    scan_count: int = 0
    scan_index: int = 0
    scan_values: tuple[tuple[str, int | float], ...] = ()
    duration_range: tuple[int, int] | None = None

    @property
    def duration(self):
        return sum(part.duration for part in self.parts)


def nanoseconds(value):
    if type(value) not in (int, float) or value < 0 or int(value) != value:
        raise ValueError(f"Expected nonnegative whole nanoseconds, got {value!r}")
    return int(value)


def bound(spec, key, variables, default=None):
    name = spec.get("shared_bindings", {}).get(key)
    if name is not None:
        return variables[name]
    return spec.get(key, default)


ARITHMETIC = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod,
}
COMPARISONS = {
    ast.Eq: operator.eq, ast.NotEq: operator.ne, ast.Lt: operator.lt,
    ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
}


class Formula:
    """Evaluate numeric template expressions without executing Python code."""

    def __init__(self, values, derived):
        self.values = {"true": True, "false": False, **values}
        self.derived = derived
        self.pending = set()

    def __call__(self, expression):
        return self.evaluate(ast.parse(expression.strip(), mode="eval").body)

    def lookup(self, name):
        if name not in self.values:
            if name in self.pending:
                raise ValueError(f"Circular template variable: {name}")
            self.pending.add(name)
            self.values[name] = self(self.derived[name])
            self.pending.remove(name)
        return self.values[name]

    def evaluate(self, node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float, bool):
            return node.value
        if isinstance(node, ast.Name):
            return self.lookup(node.id)
        if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
            return ARITHMETIC[type(node.op)](self.evaluate(node.left), self.evaluate(node.right))
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                return -self.evaluate(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +self.evaluate(node.operand)
            if isinstance(node.op, ast.Not):
                return not self.evaluate(node.operand)
        if isinstance(node, ast.Compare):
            left = self.evaluate(node.left)
            for comparator, right_node in zip(node.ops, node.comparators, strict=True):
                right = self.evaluate(right_node)
                if not COMPARISONS[type(comparator)](left, right):
                    return False
                left = right
            return True
        if isinstance(node, ast.BoolOp):
            values = map(self.evaluate, node.values)
            return all(values) if isinstance(node.op, ast.And) else any(values)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            function = {"min": min, "max": max, "abs": abs}.get(node.func.id)
            if function:
                return function(*(self.evaluate(arg) for arg in node.args))
        raise ValueError(f"Unsupported template expression: {ast.unparse(node)}")


def logic_stage(spec, variables, templates):
    params = spec["template_params"]
    template = templates[params["template_id"]]
    if template.get("mode", "compile_time") != "compile_time":
        raise ValueError(f"Runtime logic cannot be reconstructed for {spec['name']}")
    values = {var["name"]: var["default"] for var in template.get("variables", [])}
    values.update(params.get("inputs", {}))
    for key, variable in spec.get("shared_bindings", {}).items():
        prefix = "template_params.inputs."
        if key.startswith(prefix):
            values[key[len(prefix):]] = variables[variable]
    formula = Formula(values, template.get("derived", {}))
    outputs = {output["alias"]: output.get("channel") for output in template.get("outputs", [])}
    outputs.update(params.get("outputs", {}))
    actions = []
    duration = 0
    for rule in template["rules"]:
        condition = rule["condition"].strip()
        if condition == "else" or formula(condition):
            actions = rule["actions"]
            break
    pulses = []
    until_end = []
    dac_events = []
    for action in actions:
        kind = action["action_type"]
        start = nanoseconds(formula(action["start_expr"]))
        if kind == "dac_set":
            duration = max(duration, start)
            channel = outputs.get(action["output"])
            if not channel:
                raise ValueError(f"Unbound template output: {action['output']}")
            dac_events.append((channel, start, formula(action["value_expr"])))
            continue
        if kind != "ttl_pulse":
            raise ValueError(f"Unsupported template action: {kind}")
        channel = outputs.get(action["output"])
        if not channel:
            raise ValueError(f"Unbound template output: {action['output']}")
        polarity = action.get("active_high", True)
        mode = action.get("timing_mode", "fixed")
        if mode == "until_stage_end":
            until_end.append((channel, start, polarity))
        elif mode == "fixed":
            width = nanoseconds(formula(action["duration_expr"]))
            if width:
                pulses.append(Pulse(channel, start, start + width, polarity))
                duration = max(duration, start + width)
        else:
            raise ValueError(f"Unsupported template pulse timing: {mode}")
    if duration == 0:
        duration = nanoseconds(bound(spec, "duration_ns", variables))
    pulses.extend(Pulse(channel, start, duration, polarity) for channel, start, polarity in until_end if start < duration)
    return Stage(spec["name"], duration, tuple(pulses), tuple(dac_events))


def regular_stage(spec, variables):
    if spec.get("duration_mode", "fixed") != "fixed":
        raise ValueError(f"Unsupported duration mode for {spec['name']}: {spec['duration_mode']}")
    duration = nanoseconds(bound(spec, "duration_ns", variables))
    pulses = []

    def add(channel, start, end, **kwargs):
        if start > duration or end > duration:
            raise ValueError(f"{channel}: pulse outside stage {spec['name']}")
        if start < end:
            pulses.append(Pulse(channel, start, end, **kwargs))

    for pulse in spec.get("pulses", []):
        start = nanoseconds(bound(pulse, "start_ns", variables, 0))
        mode = pulse.get("timing_mode", "fixed")
        if mode == "until_stage_end":
            end = duration
        elif mode == "fixed":
            end = start + nanoseconds(bound(pulse, "duration_ns", variables))
        else:
            raise ValueError(f"Unsupported pulse timing: {mode}")
        add(pulse["channel"], start, end, active_high=pulse.get("active_high", True))

    for group in spec.get("pulse_groups", []):
        start = nanoseconds(bound(group, "start_ns", variables, 0))
        mode = group.get("timing_mode", "follow_stage")
        if mode in ("follow_stage", "until_stage_end"):
            end = duration
        elif mode == "fixed":
            end = start + nanoseconds(bound(group, "duration_ns", variables))
        else:
            raise ValueError(f"Unsupported pulse group timing: {mode}")
        for member in group["members"]:
            add(member["channel"], start, end, active_high=member.get("active_high", True))

    for pulse in spec.get("periodic_pulses", []):
        start = nanoseconds(bound(pulse, "start_ns", variables, 0))
        period = nanoseconds(bound(pulse, "period_ns", variables))
        duty = bound(pulse, "duty_cycle", variables)
        mode = pulse.get("end_mode", "stage_end")
        if mode == "stage_end":
            end = duration
        elif mode == "fixed":
            end = start + nanoseconds(bound(pulse, "duration_ns", variables))
        else:
            raise ValueError(f"Unsupported periodic end mode: {mode}")
        if period <= 0 or not 0 <= duty <= 100:
            raise ValueError(f"Invalid periodic pulse for {pulse['channel']}")
        add(pulse["channel"], start, end, period=period, duty=duty, initial_high=pulse.get("initial_high", True))
    dac_events = tuple(
        (event["bus"], nanoseconds(bound(event, "time_ns", variables)), bound(event, "code", variables))
        for event in spec.get("dac_events", [])
    )
    return Stage(spec["name"], duration, tuple(pulses), dac_events)


def build_parts(project):
    variables = {name: record["value"] for name, record in project.get("shared_variables", {}).items()}
    templates = {template["template_id"]: template for template in project.get("logic_templates", [])}
    stages = project["stages"]
    blocks = [
        (block["start_stage"], block["end_stage"], block)
        for block in project.get("repeat_blocks", []) if block.get("enabled", True)
    ]
    blocks.sort(key=lambda item: (item[0], -item[1]))
    for start, end, block in blocks:
        if not 0 <= start <= end < len(stages) or block["repeat_count"] < 1:
            raise ValueError(f"Invalid repeat block: {block['name']}")

    def children(first, last, remaining):
        parts = []
        index = first
        while index <= last:
            if remaining and remaining[0][0] == index:
                start, end, block = remaining.pop(0)
                if end > last:
                    raise ValueError(f"Crossing repeat blocks at {block['name']}")
                body = children(start, end, remaining)
                if body:
                    parts.append(Repeat(block["name"], block["repeat_count"], body))
                index = end + 1
                continue
            if remaining and remaining[0][0] < index:
                raise ValueError(f"Crossing repeat blocks at {remaining[0][2]['name']}")
            spec = stages[index]
            if spec.get("enabled", True):
                kind = spec.get("kind", "manual")
                if kind == "logic":
                    stage = logic_stage(spec, variables, templates)
                elif kind in ("manual", "hold"):
                    stage = regular_stage(spec, variables)
                else:
                    raise ValueError(f"Unsupported stage kind: {kind}")
                if stage.duration:
                    count = spec.get("repeat_count", 1)
                    if count < 1:
                        raise ValueError(f"Invalid repeat count for {stage.name}")
                    parts.append(Repeat(stage.name, count, (stage,)) if count > 1 else stage)
            index += 1
        return tuple(parts)

    return children(0, len(stages) - 1, blocks)


def apply_point(project, values):
    def replace_field(current, path, value):
        key = int(path[0]) if isinstance(current, list) else path[0]
        existing = current[key]
        copied = current.copy()
        copied[key] = replace_field(existing, path[1:], value) if len(path) > 1 else value
        return copied

    for target, value in values.items():
        project = replace_field(project, target.split("."), value)
    return project


def snapshot_project(snapshot):
    return snapshot.get("project") or snapshot.get("resolved_project") or {}


def read_schedule(snapshot, point_offset=0):
    project = snapshot_project(snapshot)
    if not project:
        raise ValueError("Snapshot lacks its programmed FPGA project")
    scan = snapshot.get("scan", {})
    points = scan["points"] if scan.get("enabled") else ()
    if scan.get("enabled") and not points:
        raise ValueError("Enabled scan has no compiled points")
    if points:
        point = points[point_offset]
        values = point["values"]
        project = apply_point(project, values)
        durations = [nanoseconds(item["duration_ns"]) for item in points]
        schedule = Schedule(
            build_parts(project), len(points), point["index"], tuple(values.items()),
            (min(durations), max(durations)),
        )
        expected = durations[point_offset]
    else:
        schedule = Schedule(build_parts(project))
        expected = scan.get("duration_ns")
    if schedule.duration <= 0:
        raise ValueError("Snapshot has no enabled stages with a positive duration")
    if expected is not None and schedule.duration != expected:
        raise ValueError(f"Reconstructed duration {schedule.duration} ns differs from compiled {expected} ns")
    return schedule
