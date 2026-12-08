"""Render paired seed estimates and generate LaTeX values for the direction experiment."""
import argparse
import math
from pathlib import Path

import numpy as np
from reportlab.pdfgen.canvas import Canvas

from .io import load_config, read_rows
from .match_rt_report import error_bar
from .plot import Axis, HEIGHT, INDIGO, MUTED, OCHRE, SLATE, TEAL, WIDTH, text


def ticks(values):
    low, high = min(0, min(values)), max(0.5, max(values))
    gap = (high - low) / 4.5
    scale = 10 ** math.floor(math.log10(gap))
    spacing = next(step for step in (1, 2, 2.5, 5, 10) if step * scale >= gap) * scale
    marks = np.arange(math.floor(low / spacing), math.ceil(high / spacing) + 1) * spacing
    return marks


def figure(path, summary, rows):
    c = Canvas(str(path), pagesize=(WIDTH, HEIGHT), invariant=True)
    c.setTitle("Delay-state direction compared with equal-length and training controls")
    selected = [r for r in rows if r["policy"] == "exact" and r["population"] == "joint"]
    exact = summary["results"]["exact_joint"]
    series = [(float(r["timing"]), float(r["random_reference"])) for r in selected]
    marks = ticks(np.asarray(series).ravel().tolist())
    a = Axis(c, 43, 202, (-.34, 1.34), (marks[0], marks[-1]))
    a.frame("A", "Paired effects in each network seed", "Bidirectional RT effect (ms)", marks, lambda v: f"{v:g}")
    for offset, (target, control) in zip(np.linspace(-.05, .05, len(series)), series):
        a.series((offset, 1+offset), (target, control), SLATE, width=.75, alpha=.6)
        a.point(offset, target, TEAL, radius=2, alpha=.75)
        a.point(1+offset, control, OCHRE, radius=2, alpha=.75)
    for x, key, color in ((0, "timing", TEAL), (1, "random_reference", OCHRE)):
        error_bar(a, x, exact[key], color)
    a.category(0, "Timing\ndirection")
    a.category(1, "Stronger random\n95th percentile")
    text(c, 40, 14, "One line per training seed.", 8.1, MUTED)

    comparisons = (("over_random_reference", "Random\nreference"),
                   ("over_content", "Cue\nidentity"), ("over_neutral_matched", "50/50\ntiming"))
    marks = ticks([v for key, _ in comparisons for v in (exact[key]["ci95"] or [exact[key]["mean"]])])
    b = Axis(c, 326, 207, (-.4, 2.4), (marks[0], marks[-1]))
    b.frame("B", "Timing minus each comparator", "Paired difference in effect (ms)", marks, lambda v: f"{v:g}")
    for i, (key, label) in enumerate(comparisons):
        error_bar(b, i, exact[key], (TEAL, INDIGO, OCHRE)[i])
        b.category(i, label)
    text(c, 306, 14, "Positive values favor the 80/20 timing direction.", 8.1, MUTED)
    c.save()


def write_values(path, summary):
    results = summary["results"]
    exact = results["exact_joint"]
    def ci(row):
        return "---" if row["ci95"] is None else "[{:.2f}, {:.2f}]".format(*row["ci95"])
    supported = summary["primary_supported"]
    values = dict(Seeds=str(len(summary["seeds"])), Axes=str(summary["axes"]),
                  Trials=f"{summary['trials_per_cell']:,}", Joint=f"{100*exact['timing_joint_correct']['mean']:.1f}",
                  Cue=f"{exact['content']['mean']:.2f}", CueDiff=f"{exact['over_content']['mean']:.2f}",
                  CueCI=ci(exact["over_content"]), Neutral=f"{exact['neutral_matched']['mean']:.2f}",
                  TrainDiff=f"{exact['over_neutral_matched']['mean']:.2f}", TrainCI=ci(exact["over_neutral_matched"]),
                  Rule=("主比较达到事先规定的两项标准。" if supported else
                        "主比较未同时达到事先规定的两项标准。" if supported is False else "单种子运行不作跨种子推断。"))
    table = []
    for label, key in (("等长，共同答对", "exact_joint"), ("限幅，共同答对", "clipped_joint"),
                       ("等长，全部试次", "exact_all")):
        r = results[key]
        d = r["over_random_reference"]
        table.append(f"{label} & {r['timing']['mean']:.2f} & {r['random_reference']['mean']:.2f} & "
                     f"{d['mean']:.2f} {ci(d)} & {d['positive']}/{d['n']} & {d['p_one_sided_sign']:.3f}" + r" \\")
    values["Rows"] = "\n" + "\n".join(table) + "\n"
    lines = ["% Generated from frozen pre-probe direction controls."] + [
        r"\newcommand{\Dir" + name + "}{" + value + "}" for name, value in values.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf8")


def build(results, output):
    summary = load_config(results / "summary.json")
    (output / "figures").mkdir(parents=True, exist_ok=True)
    figure(output / "figures/directions.pdf", summary, read_rows(results / "by_seed.csv"))
    write_values(output / "direction-values.tex", summary)
    print(f"Wrote direction-control figure and report values to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.results, args.output)
