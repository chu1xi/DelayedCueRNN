"""Draw pre-probe mean equalization results and write the report's numeric macros."""
import argparse
from pathlib import Path

import numpy as np
from reportlab.pdfgen.canvas import Canvas

from .directions_report import ticks
from .io import load_config, read_rows
from .match_rt_report import error_bar
from .plot import Axis, HEIGHT, INDIGO, MUTED, TEAL, WIDTH, legend, text


def ci(row):
    return "---" if row["ci95"] is None else "[{:.2f}, {:.2f}]".format(*row["ci95"])


def figure(path, summary, seed_rows):
    groups = ("original", "replication")
    colors = (TEAL, INDIGO)
    exact = [summary["results"][name]["correct"] for name in groups]
    arms = (("native", "Native"), ("residual", "Equalize\nresidual"),
            ("content_span", "Equalize\ncue span"), ("full", "Equalize\nboth"))
    values = [v for g in exact for k, _ in arms for v in (g[k+"_cost"]["ci95"] or [g[k+"_cost"]["mean"]])]
    marks = ticks(values)
    c = Canvas(str(path), pagesize=(WIDTH, HEIGHT), invariant=True)
    c.setTitle("Natural timing cost after separating cue-mean and residual components")
    a = Axis(c, 43, 213, (-.43, 3.43), (marks[0], marks[-1]))
    a.frame("A", "Natural timing cost after equalization", "Rare minus usual median RT (ms)", marks, lambda v: f"{v:g}")
    for i, (key, label) in enumerate(arms):
        for offset, color, group in zip((-.10,.10), colors, exact):
            error_bar(a, i+offset, group[key+"_cost"], color)
        a.category(i, label)
    legend(c, (("Original seeds", TEAL, 104), ("Replication seeds", INDIGO, 0)), 39, 12)
    stats = [[float(r["primary_ms"]) for r in seed_rows if r["mode"] == "correct" and r["cohort"] == name]
             for name in groups]
    marks = ticks(sum(stats, []))
    b = Axis(c, 328, 203, (-.42, 1.42), (marks[0], marks[-1]))
    b.frame("B", "Residual attenuation above controls", "Attenuation minus sham 95th percentile (ms)",
            marks, lambda v: f"{v:g}")
    for i, (sample, group, color) in enumerate(zip(stats, exact, colors)):
        for off, val in zip(np.linspace(-.11,.11,len(sample)), sample):
            b.point(i+off, val, color, radius=2, alpha=.62)
        error_bar(b, i, group["primary_ms"], color)
        b.category(i, ("Original\nseeds", "Replication\nseeds")[i])
    text(c, 307, 12, "Each small point is one independent training seed.", 7.7, MUTED)
    c.save()


def values(path, summary):
    cohorts = summary["cohorts"]
    group = summary["results"]
    vals = dict(Trials=f"{summary['trials_per_cell']:,}", Shams=str(summary["sham_directions"]))
    table, verdict = [], []
    for g, lab, tag in (("original","原训练组","Orig"), ("replication","独立训练组","Rep")):
        stats = group[g]["correct"]
        primary = stats["primary_ms"]
        table.append(f"{lab} & {stats['residual_drop']['mean']:.2f} & {stats['sham_q95']['mean']:.2f} & "
                     f"{primary['mean']:.2f} {ci(primary)} & {primary['positive']}/{len(cohorts[g])} & "
                     f"{primary['p_sign']:.3f}" + r" \\")
        verdict.append(primary["passes"])
        for key, field in (("Base","native_cost"), ("Both","full_cost"), ("Span","content_span_drop"),
                           ("Rest","residual_drop")):
            vals[tag+key] = f"{stats[field]['mean']:.2f}"
        energy = group[g]["geometry"]["residual_energy_pct"]["mean"]
        vals[tag+"Energy"] = "---" if energy is None else f"{energy:.1f}"
        remaining = group[g]["geometry"]["held_remaining_pct"]["mean"]
        vals[tag+"Held"] = "---" if remaining is None else f"{remaining:.1f}"
        for label, mode in (("Clip","clipped"), ("Joint","joint")):
            vals[tag+label] = f"{group[g][mode]['primary_ms']['mean']:.2f}"
    if None in verdict:
        interpretation = "单种子快速运行仅检查计算流程。"
    elif all(verdict):
        interpretation = "两组分别通过主判据，支持身份均值空间外的时距分量对网络的自然时机成本有贡献。"
    elif any(verdict):
        which = "原训练组" if verdict[0] else "独立训练组"
        interpretation = f"{which}通过主判据，两批结果尚不足以确认空间外分量稳定超过匹配对照。"
    else:
        interpretation = "两组均未通过主判据，空间外分量的作用未稳定超过匹配对照。"
    vals.update(Rows="\n"+"\n".join(table)+"\n", Verdict=interpretation)
    body = ["% Computed from fresh trials on frozen networks."] + [
        r"\newcommand{\Comp"+k+"}{"+v+"}" for k,v in vals.items()]
    path.write_text("\n".join(body)+"\n", encoding="utf8")


def build(results, output):
    s = load_config(results/"summary.json")
    (output/"figures").mkdir(parents=True, exist_ok=True)
    figure(output/"figures/components.pdf", s, read_rows(results/"by_seed.csv"))
    values(output/"component-values.tex", s)
    print(f"Wrote physical-cell costs and residual-control figure to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    build(args.results, args.output)
