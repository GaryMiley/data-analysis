"""Portable summary, figures, metadata and counts for a result revision."""

from html import escape
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED

from arm_daily.store import encode
from arm_daily.workflow import csv_export, describe, result_evidence, wilson


def bundle(data):
    report = data["report"]
    summary = describe(report)
    figure = plot(summary, report, "png")
    output = BytesIO()
    with ZipFile(output, "w", ZIP_DEFLATED) as z:
        z.writestr("summary.pdf", pdf(data, summary, figure))
        z.writestr("counts.csv", csv_export(report))
        z.writestr("result.json", encode({
            "id": data["id"], "name": data["name"], "version": data["version"], "fingerprint": data["fingerprint"],
            "source": data.get("source"), "summary": summary, "report": report,
        }))
        if figure:
            z.writestr("result.png", figure)
    return output.getvalue()


def selected_metric(summary, report):
    ref = summary.get("primary", {}).get("ref")
    return result_evidence(report, ref, 0, 1000000) if ref else None


def plot(summary, report, fmt):
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.figure import Figure

    evidence = selected_metric(summary, report)
    if not evidence:
        return None
    fit_item = summary["primary"].get("fit")
    show_residuals = bool(len(evidence["axes"]) == 1 and fit_item)
    fig = Figure(figsize=(6.3, 4.25 if show_residuals else 3.1), layout="constrained")
    if show_residuals:
        ax, residual = fig.subplots(2, 1, sharex=True, height_ratios=[3, 1])
    else:
        ax = fig.subplots()
    if population := summary["primary"].get("population"):
        labels = [p["state"] for p in population]
        heights = [p["value"] for p in population]
        errors = ([max(0, p["value"] - p["interval"][0]) for p in population],
                  [max(0, p["interval"][1] - p["value"]) for p in population])
        targets = set((summary.get("circuit") or {}).get("targets", []))
        patches = ax.bar(labels, heights, color=["#085a74" if p in targets else "#7198a8" for p in labels],
                         yerr=errors, capsize=3, label="Observed")
        if "ideal" in population[0]:
            for patch in patches:
                patch.set_width(.34)
            ax.bar([i+.23 for i in range(len(labels))], [p["ideal"] for p in population],
                   width=.32, fill=False, edgecolor="#085a74", label="Ideal")
            ax.legend(loc="best")
        ax.set(xlabel="Bit string", ylabel="Probability", ylim=(0, 1.05))
    elif len(evidence["axes"]) in (1, 2):
        primary = summary["primary"]
        observed = fit_item["observable"] if fit_item else evidence["metric"]
        parity = observed == "parity" or evidence["states"] and observed not in evidence["states"]
        values, intervals = [], []
        for n, counts in zip(evidence["denominator"], evidence["counts"], strict=True):
            if not n:
                values.append(None); intervals.append(None)
                continue
            if evidence["states"]:
                hits = (sum(count for i, count in enumerate(counts) if i.bit_count() % 2 == 0)
                        if parity else counts[evidence["states"].index(observed)])
            else:
                hits = counts
            c = wilson(hits, n)
            values.append(2*hits/n-1 if parity else hits/n)
            intervals.append([2*c[0]-1, 2*c[1]-1] if parity else c)
        if len(evidence["axes"]) == 1:
            rows = [(coordinate[0], value, ci) for coordinate, value, ci in zip(evidence["points"], values, intervals) if ci]
            if not rows:
                return None
            x, y, cis = zip(*rows)
            ax.errorbar(x, y, yerr=([max(0, a-c[0]) for a,c in zip(y,cis)], [max(0,c[1]-a) for a,c in zip(y,cis)]),
                        fmt="o", color="#085a74", ms=3, capsize=2)
            if fit_item:
                fit = fit_item["fit"]
                models = {"cosine": "Cosine", "exponential": "Exp. damped cosine",
                          "gaussian": "Gaussian damped cosine", "phase_harmonic": "Fixed harmonic",
                          "single_lorentzian": "Single Lorentzian", "double_lorentzian": "Double Lorentzian",
                          "single_gaussian": "Single Gaussian", "double_gaussian": "Double Gaussian"}
                label = models.get(fit["model"], fit["model"])
                if hz := fit["parameters"].get("fringe_frequency_hz", fit["parameters"].get("rabi_frequency_hz")):
                    if hz >= 1e6:
                        label += f" ({hz / 1e6:.4g} MHz)"
                    elif hz >= 1e3:
                        label += f" ({hz / 1e3:.4g} kHz)"
                    else:
                        label += f" ({hz:.4g} Hz)"
                ax.plot(fit["x"], fit["y"], color="#bc612e", linewidth=1.5, label=label)
                for candidate in fit.get("alternatives", []):
                    ax.plot(candidate["x"], candidate["y"], color="#617232", linewidth=1, linestyle="--",
                            label=models.get(candidate["model"], candidate["model"]))
                ax.legend(loc="best")
                residual.axhline(0, color="#94a5aa", linewidth=.8)
                residual.scatter(fit["residual_x"], fit["residuals"], color="#085a74", s=10)
                residual.set(ylabel="Residual", xlabel=axis_label(evidence["axes"][0]))
            ax.set_ylabel("Conditional survival" if observed == "survival" else str(observed))
        else:
            rows = [(coordinate, value) for coordinate, value in zip(evidence["points"], values) if value is not None]
            if not rows:
                return None
            scatter = ax.scatter([c[0] for c,v in rows], [c[1] for c,v in rows], c=[v for c,v in rows],
                                 marker="s", vmin=-1 if parity else 0, vmax=1, cmap="viridis")
            fig.colorbar(scatter, ax=ax, label=str(observed))
            ax.set_ylabel(axis_label(evidence["axes"][1]))
        if not show_residuals:
            ax.set_xlabel(axis_label(evidence["axes"][0]))
    else:
        return None
    out = BytesIO()
    fig.savefig(out, format=fmt, dpi=165)
    return out.getvalue()


def axis_label(axis):
    return f"{axis.get('name', '')} ({axis.get('unit', '')})"


def pdf(data, summary, figure=None):
    from reportlab.lib import colors
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer

    pdfmetrics.registerFont(UnicodeCIDFont("STSong-Light"))
    styles = {name: ParagraphStyle(name, fontName="STSong-Light", fontSize=size, leading=size+5,
                                     textColor=colors.HexColor("#123540"), wordWrap="CJK", spaceAfter=6)
              for name,size in [("title", 20), ("h", 13), ("p", 10.5)]}
    parts = []
    def add(text, style="p"):
        parts.append(Paragraph(escape(str(text)), styles[style]))
    add("ARM 实验分析报告", "title")
    add(f"{data['name']} / v{data['version']} / {data['id']}")
    add(summary["headline"], "h")
    add(f"统计范围 {summary['batches']} 个批次，{summary['observed_points']}/{summary['points']} 个有数据的批次点，"
        f"纳入 {summary['trials']} 次试验。")
    acquisition = summary.get("acquisition", {})
    if "completed_sequences" in acquisition:
        add(f"采集停止记录 {acquisition['completed_sequences']} 个完成序列。")
    for item in acquisition.get("tasks", []):
        add(f"{item['task']} / {item['state']} / {item['executions']} 次任务执行")
    if config := summary.get("circuit"):
        add(f"线路定义 初态 |{config['initial']}〉，{config['basis']} 基。目标位串 {'、'.join(config['targets']) or '待填写'}。")
    primary = summary.get("primary", {})
    if primary:
        add(f"代表结果 {primary['batch']}，{primary['label']}，证据 {primary['ref']}，有效分母 {primary['effective']}。")
    if target := primary.get("target"):
        add(f"目标占比 {target['value']:.2%}，95% 区间 {target['interval'][0]:.2%}–{target['interval'][1]:.2%}。")
    if primary.get("fit"):
        fit = primary["fit"]["fit"]
        titles = {"double_lorentzian": "双洛伦兹谷", "double_gaussian": "双高斯谷",
                  "single_lorentzian": "单洛伦兹谷", "single_gaussian": "单高斯谷",
                  "cosine": "无衰减余弦", "exponential": "指数衰减余弦", "gaussian": "高斯包络余弦"}
        add(f"采用模型 {titles.get(fit['model'], fit['model'])}，{fit['points']} 个有效扫描点。"
            "区间为固定模型条件下的近似值。")
        for label, value in fit["parameters"].items():
            unit = fit["units"].get(label, "")
            factor = 1
            if unit == "Hz" and abs(value) >= 1e6:
                unit, factor = "MHz", 1e6
            elif unit == "Hz" and abs(value) >= 1e3:
                unit, factor = "kHz", 1e3
            if unit == "ns" and label.startswith("T2") and abs(value) >= 1000:
                unit, factor = "µs", 1000
            interval = fit.get("intervals", {}).get(label)
            clause = f"，近似 95% 区间 {interval[0]/factor:.5g}–{interval[1]/factor:.5g}" if interval else ""
            label = {"period": "周期", "fringe_frequency_hz": "条纹频率", "rabi_frequency_hz": "Rabi 频率",
                     "center_1": "低频谷中心", "center_2": "高频谷中心", "splitting": "两谷间距",
                     "fwhm_1": "低频谷 FWHM", "fwhm_2": "高频谷 FWHM"}.get(label, label)
            add(f"{label} {value/factor:.6g} {unit}{clause}")
        if primary["fit"]["protocol"] == "frequency_scan":
            for model in fit["models"]:
                if "center_2" in model["parameters"]:
                    parameters = model["parameters"]
                    unit = model["units"]["center_1"]
                    add(f"{titles.get(model['model'], model['model'])}，两谷中心 "
                        f"{parameters['center_1']:.5g} 和 {parameters['center_2']:.5g} {unit}，"
                        f"间距 {parameters['splitting']:.4g} {unit}。AICc {model['score']:.4g}。")
        for note in primary["fit"].get("notes", []):
            add(note)
    if figure:
        picture = Image(BytesIO(figure))
        picture.drawWidth = 460
        picture.drawHeight = 460 * picture.imageHeight / picture.imageWidth
        parts.append(picture)
        parts.append(Spacer(1, 7))
    if rev := data["report"].get("reanalysis"):
        add(f"复算对照（来源 v{rev['base_version']}）", "h")
        choices = rev["options"]
        filters = [f"{label} {'、'.join(map(str, choices[key]))}" for key, label in
                   [("batches", "批次"), ("readouts", "读出"), ("exclude_channels", "排除通道")] if choices.get(key)]
        if config := choices.get("circuit"):
            filters.append("采用本页所列线路定义"+(f"，指定分组 {config['group']}" if config.get("group") else ""))
        if filters:
            add("复算条件 " + "。".join(filters) + "。")
        labels = {"batches": "统计批次", "observed_points": "有数据的批次点", "trials": "纳入试验", "effective": "代表读出有效分母"}
        delta = rev["before_after"]
        for label, pair in delta["counts"].items():
            add(f"{labels.get(label, label)}，{pair[0]} → {pair[1]}")
        for row in delta["fits"]:
            add(f"{row['name']} {row['before']:.5g} → {row['after']:.5g} {row.get('unit') or ''}")
    add("证据与限制", "h")
    for warning in summary["limitations"][:12]:
        add(warning)
    if review := data["report"].get("codex_review"):
        add("Codex 复核意见", "h")
        add(review["answer"])
        for limit in review["limits"]:
            add(limit)
    add("原始来源 " + str(data.get("source", "")))
    add("结果指纹 " + data["fingerprint"])
    out = BytesIO()
    SimpleDocTemplate(out, title=data["name"], leftMargin=54, rightMargin=54, topMargin=47, bottomMargin=42).build(parts)
    return out.getvalue()
