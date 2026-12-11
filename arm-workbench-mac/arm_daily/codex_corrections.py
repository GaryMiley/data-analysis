"""Run Codex-selected fits against exact archived observations."""

from arm_daily.adaptive import TIME_SECONDS, adaptive_fit
from arm_daily.spectra import FREQUENCY_UNITS, fit_dips


MODELS = ("rabi", "ramsey", "echo", "parity", "phase_control", "drive_duration",
          "empirical_period", "frequency_scan")


def observations(batch):
    for index, row in enumerate(batch["collective"]):
        if row["metric"] == "loading":
            continue
        ref = f"{batch['id']}/collective/{index}"
        if row["metric"] == "states":
            if len(row["states"]) >= 4:
                yield ref, row, "parity", row["parity"]
            for state, values in zip(row["states"], zip(*row["probability"])):
                yield ref, row, state, values
        else:
            yield ref, row, row["metric"], row["value"]


def inspectable_curves(batch, recipe):
    if len(batch["axes"]) != 1:
        return []
    axis = batch["axes"][0]
    curves = []
    for ref, row, observed, values in observations(batch):
        if observed in row.get("states", ()) and observed != row["states"][0]:
            continue
        key = (row["label"], observed, row.get("readout"))
        current = recipe.get(key)
        data = [(point[0], round(value, 5), shots)
                for point, value, shots in zip(batch["points"], values, row["shots"], strict=True)
                if value is not None and shots > 0]
        if not data:
            continue
        stride = max(1, (len(data) + 62) // 63)
        curves.append({"ref": ref, "observable": observed, "label": row["label"],
                       "readout": row.get("readout"), "axis": axis["name"], "unit": axis.get("unit"),
                       "valid_points": len(data), "sample_stride": stride, "samples_x_y_n": data[::stride],
                       "has_local_fit": bool(current and current["fit"])})
    return sorted(curves, key=lambda row: (-row["valid_points"], row["observable"] == "survival"))[:2]


def correction(report, action):
    """Validate a selected series and use every available point of that series."""
    ref, observable, protocol = (action.get(key) for key in ("ref", "observable", "protocol"))
    response = {"ref": ref, "observable": observable, "protocol": protocol,
                "reason": str(action.get("reason", ""))[:600]}
    if protocol not in MODELS:
        return response | {"status": "unsupported", "detail": "请求的模型不在可复算范围。"}
    for batch in report["batches"]:
        if len(batch["axes"]) != 1 or not isinstance(ref, str) or not ref.startswith(f"{batch['id']}/"):
            continue
        match = next(((row, values) for name, row, measured, values in observations(batch)
                      if (name, measured) == (ref, observable)), None)
        if match is None:
            break
        row, values = match
        axis = batch["axes"][0]
        unit = axis.get("unit")
        x = [point[0] for point in batch["points"]]
        response.update(batch=batch["id"], label=row["label"], readout=row.get("readout"),
                        axis={key: axis.get(key) for key in ("name", "unit")})
        rejected = []
        try:
            if protocol == "frequency_scan":
                if str(unit).lower() not in FREQUENCY_UNITS or observable == "parity":
                    return response | {"status": "unsupported", "detail": "谱谷拟合需有频率单位及事件计数。"}
                counts = row["counts"]
                if row["metric"] == "states":
                    index = row["states"].index(observable)
                    counts = [point[index] for point in counts]
                fit = fit_dips(x, counts, row["shots"], unit, reject=rejected.append)
            else:
                if protocol in {"rabi", "ramsey", "echo", "drive_duration", "phase_control"} and unit not in TIME_SECONDS:
                    return response | {"status": "unsupported", "detail": "此协议需要有单位的实测时长。"}
                if (protocol == "parity") != (observable == "parity"):
                    return response | {"status": "unsupported", "detail": "奇偶性拟合需用同期联合读出的奇偶性。"}
                fit = adaptive_fit(x, values, row["shots"], protocol, unit, probability=observable != "parity",
                                   width=len(row.get("states", [""])[0]), reject=rejected.append)
        except (ValueError, TypeError, KeyError, IndexError, RuntimeError, ArithmeticError) as error:
            return response | {"status": "insufficient", "detail": str(error)}
        if fit is None:
            return response | {"status": "insufficient", "detail": next(iter(rejected), "数据未支持候选模型。")}
        return response | {"status": "computed", "fit": fit}
    return response | {"status": "unsupported", "detail": "找不到指定的一维读出或观测量。"}


def correction_summary(action):
    summary = {key: value for key, value in action.items() if key != "fit"}
    if fit := action.get("fit"):
        summary["fit"] = {key: fit[key] for key in ("model", "parameters", "units", "intervals",
                                                   "points", "residual_rms", "aicc_gain")}
    return summary
