"""Show the primary test and task-related alternatives in disjoint training cohorts."""
import argparse
from pathlib import Path

import numpy as np
from reportlab.pdfgen.canvas import Canvas

from .directions_report import ticks
from .io import load_config, read_rows
from .match_rt_report import error_bar
from .plot import Axis, HEIGHT, INDIGO, MUTED, TEAL, WIDTH, legend, text


def comparison_figure(path, groups, rows):
    c = Canvas(str(path), pagesize=(WIDTH, HEIGHT), invariant=True)
    c.setTitle("Generalization of delay-direction effects to independently trained networks")
    exact = [g["results"]["exact_joint"] for g in groups]
    samples = [[float(r["over_random_reference"]) for r in source if r["policy"] == "exact"
                and r["population"] == "joint"] for source in rows]
    m = ticks(sum(samples, []))
    a = Axis(c, 45, 197, (-.45, 1.45), (m[0], m[-1]))
    a.frame("A", "Primary advantage in individual seeds", "Timing minus random reference (ms)", m, lambda v: f"{v:g}")
    for group, (values, color, label) in enumerate(zip(samples, (TEAL, INDIGO), ("Original", "New"))):
        for offset, v in zip(np.linspace(-.11, .11, len(values)), values):
            a.point(group+offset, v, color, radius=2, alpha=.55)
        error_bar(a, group, exact[group]["over_random_reference"], color)
        a.category(group, label + "\nseeds")
    text(c, 40, 14, "Each small dot is a separately trained seed.", 7.9, MUTED)

    comparisons = (("over_content", "Cue identity"), ("over_neutral_matched", "50/50 timing"))
    limits = [v for g in exact for key, _ in comparisons for v in (g[key]["ci95"] or [g[key]["mean"]])]
    m = ticks(limits)
    b = Axis(c, 328, 200, (-.4, 1.4), (m[0], m[-1]))
    b.frame("B", "Contrasts with task-related directions", "80/20 timing minus comparator (ms)", m, lambda v: f"{v:g}")
    for j, (key, label) in enumerate(comparisons):
        for i, (offset, color) in enumerate(((-.09, TEAL), (.09, INDIGO))):
            error_bar(b, j+offset, exact[i][key], color)
        b.category(j, label)
    legend(c, (("Original seeds", TEAL, 99), ("New seeds", INDIGO, 0)), 307, 14)
    c.save()


def text_values(path, groups):
    def ci(stat):
        return "---" if stat["ci95"] is None else "[{:.2f}, {:.2f}]".format(*stat["ci95"])
    rows = []
    for group, name in zip(groups, ("原种子", "新种子")):
        r = group["results"]["exact_joint"]
        delta = r["over_random_reference"]
        rows.append(f"{name} & {r['timing']['mean']:.2f} & {r['random_reference']['mean']:.2f} & "
                    f"{delta['mean']:.2f} {ci(delta)} & {delta['positive']}/{delta['n']} & "
                    f"{delta['p_one_sided_sign']:.3f}" + r" \\")
    rep = groups[1]
    r = rep["results"]["exact_joint"]
    primary = rep["primary_supported"]
    verdict = ("新网络单独达到两项预设判据。" if primary is True else
               "新网络单独检验时，未同时达到两项预设判据。" if primary is False else
               "快速模式只演示流程，单种子不作跨种子推断。")
    vals = dict(Rows="\n" + "\n".join(rows) + "\n", Verdict=verdict,
                Seeds=", ".join(str(s) for s in rep["seeds"]), Count=str(len(rep["seeds"])),
                NetCount=str(3*len(rep["seeds"])), Joint=f"{100*r['timing_joint_correct']['mean']:.1f}")
    for label, key in (("Content", "over_content"), ("Training", "over_neutral_matched")):
        vals[label] = f"{r[key]['mean']:.2f}"
        vals[label+"CI"] = ci(r[key])
    for label, key in (("Clip", "clipped_joint"), ("All", "exact_all")):
        d = rep["results"][key]["over_random_reference"]
        vals[label] = f"{d['mean']:.2f}"
        vals[label+"CI"] = ci(d)
        vals[label+"N"] = str(d["positive"])
        vals[label+"P"] = f"{d['p_one_sided_sign']:.3f}"
    lines = ["% Independently trained replication, fixed RT parameters from the original family."] + [
        r"\newcommand{\Rep" + k + "}{" + v + "}" for k, v in vals.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf8")


def build(original, replication, output):
    groups = [load_config(folder/"summary.json") for folder in (original, replication)]
    if set(groups[0]["seeds"]) & set(groups[1]["seeds"]):
        raise ValueError("Original and replication seeds overlap.")
    rows = [read_rows(folder/"by_seed.csv") for folder in (original, replication)]
    (output/"figures").mkdir(parents=True, exist_ok=True)
    comparison_figure(output/"figures/direction_replication.pdf", groups, rows)
    text_values(output/"replication-values.tex", groups)
    print(f"Wrote independent-seed comparison and values to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, required=True)
    parser.add_argument("--replication", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.original, args.replication, args.output)
