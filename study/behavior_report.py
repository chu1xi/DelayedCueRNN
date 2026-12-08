"""Draw the human timing and cross-task accuracy figures and generate report values."""

import argparse
import math
from pathlib import Path

from reportlab.pdfgen.canvas import Canvas

from .io import load_config
from .plot import Axis, GRID, HEIGHT, INDIGO, INK, MUTED, OCHRE, TEAL, WIDTH, legend, text


COHORTS = (("initial", "Initial", TEAL), ("replication", "Replication", OCHRE))


def limits(row):
    return row["percentile95"] or [row["mean"], row["mean"]]


def interval(axis, x, result, color):
    low, high = limits(result)
    cx, y0 = axis.xy(x, low)
    _, y1 = axis.xy(x, high)
    c = axis.canvas
    c.setStrokeColor(color)
    c.setLineWidth(1.4)
    c.line(cx, y0, cx, y1)
    for y in (y0, y1):
        c.line(cx - 3.6, y, cx + 3.6, y)
    axis.point(x, result["mean"], color, radius=3.8)


def human_figure(path, human):
    c = Canvas(str(path), pagesize=(WIDTH, HEIGHT), invariant=True)
    c.setTitle("Temporal expectation in two human delayed-match experiments")
    a = Axis(c, 46, 205, (-.45, 1.45), (-2, 4))
    a.frame("A", "Choice accuracy by actual delay", "Usual minus rare (percentage points)",
            range(-2, 5), lambda v: f"{v:d}")
    b = Axis(c, 329, 204, (-.55, 1.55), (-5, 35))
    b.frame("B", "Correct response times", "Rare minus usual (ms)", range(0, 36, 10), str)
    for i, (key, label, color) in enumerate(COHORTS):
        sample = human[key]["primary"]
        for g, metric in enumerate(("short_gain", "long_gain")):
            interval(a, g + (i - .5) * .19, sample[metric], color)
        interval(b, i, sample["correct_rt_cost_ms"], color)
        b.category(i, label)
    a.category(0, "1.0 s")
    a.category(1, "2.2 s")
    legend(c, (("Initial", TEAL, 75), ("Replication", OCHRE, 0)), 70, 21)
    text(c, 329, 21, "Positive values indicate faster usual trials.", 8.4, MUTED)
    c.save()


def bridge_figure(path, human, model):
    sources = [(label + " cohort", human[key]["primary"]["accuracy"], color, "people")
               for key, label, color in COHORTS]
    sources.append(("Two-stage RNN", model["gain_pp"], INDIGO, "seed pairs"))
    low = min(-1, math.floor(min(limits(row)[0] for _, row, _, _ in sources)))
    high = max(3, math.ceil(max(limits(row)[1] for _, row, _, _ in sources)))
    left, width = 155, 238

    def at(value):
        return left + width * (value - low) / (high - low)

    c = Canvas(str(path), pagesize=(WIDTH, 185), invariant=True)
    c.setTitle("Accuracy contrast in two human cohorts and paired network initializations")
    text(c, 12, 166, "Accuracy benefit of the usual cue time", size=12, bold=True)
    text(c, 409, 145, "Mean [95% interval]", size=9.2, bold=True)
    tick_step = max(1, math.ceil((high - low) / 7))
    for tick in range(low, high + 1):
        if tick and tick % tick_step:
            continue
        c.setStrokeColor(MUTED if tick == 0 else GRID)
        c.setLineWidth(1 if tick == 0 else .55)
        c.line(at(tick), 38, at(tick), 140)
        text(c, at(tick), 24, str(tick), 8.6, MUTED, align="center")
    for y, (label, row, color, unit) in zip((121, 88, 55), sources):
        text(c, 12, y + 2, label, 10.4, INK, bold=True)
        text(c, 12, y - 10, f"{row['n']} {unit}", 8.6, MUTED)
        lo, hi = limits(row)
        c.setStrokeColor(color)
        c.setLineWidth(1.7)
        if row["percentile95"] is not None:
            c.line(at(lo), y, at(hi), y)
            for end in (lo, hi):
                c.line(at(end), y - 3.4, at(end), y + 3.4)
        c.setFillColor(color)
        c.circle(at(row["mean"]), y, 4, stroke=0, fill=1)
        ci_text = f"[{lo:.2f}, {hi:.2f}]" if row["percentile95"] is not None else "[single pair]"
        text(c, 409, y - 3, f"{row['mean']:+.2f}  {ci_text}", size=9.4)
    text(c, left + width / 2, 8, "Usual minus rare (percentage points)", 8.8, MUTED, align="center")
    c.save()


def values_file(path, summary):
    data = {}
    def add_effect(tag, row, digits):
        data[tag] = f"{row['mean']:.{digits}f}"
        ci = row["percentile95"]
        data[tag + "CI"] = "---" if ci is None else f"[{ci[0]:.{digits}f}, {ci[1]:.{digits}f}]"

    for key, tag in (("initial", "Initial"), ("replication", "Replication")):
        h = summary["human"][key]
        primary = h["primary"]
        data[tag + "N"] = str(primary["accuracy"]["n"])
        data[tag + "Trials"] = f"{primary['n_trials']:,}"
        for field, label in (("usual_acc_pct", "Usual"), ("rare_acc_pct", "Rare")):
            data[tag + label] = f"{primary[field]:.2f}"
        add_effect(tag + "Gain", primary["accuracy"], 2)
        add_effect(tag + "RT", primary["correct_rt_cost_ms"], 1)
        add_effect(tag + "History", h["history"]["accuracy"], 2)
        add_effect(tag + "All", h["all_complete"]["accuracy"], 2)
        authors = summary["authors_check"][key]
        data[tag + "AuthorsN"] = str(authors["n"])
        data[tag + "Authors"] = f"{authors['balanced_accuracy_usual_minus_rare_pp']:.2f}"
    model = summary["model"]
    data["ModelN"] = str(model["gain_pp"]["n"])
    data["ModelPositive"] = str(model["gain_pp"]["positive"])
    data["ModelZero"] = str(model["gain_pp"]["zero"])
    add_effect("ModelGain", model["gain_pp"], 2)
    add_effect("ModelPro", model["pro_gain_pp"], 2)
    add_effect("ModelError", model["error_improvement"], 3)
    for group, tag in (("usual", "Usual"), ("rare", "Rare")):
        data["Model" + tag] = f"{100*model[group+'_retro_acc']:.2f}"
        data["Error" + tag] = f"{model[group+'_error']:.3f}"
    lines = ["% Generated from the public human counts and archived model test arrays."]
    lines.extend(r"\newcommand{\Bridge" + key + "}{" + value + "}" for key, value in data.items())
    path.write_text("\n".join(lines) + "\n", encoding="utf8")


def build(results, output):
    summary = load_config(results / "summary.json")
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    human_figure(figures / "human_timing.pdf", summary["human"])
    bridge_figure(figures / "human_model_accuracy.pdf", summary["human"], summary["model"])
    values_file(output / "behavior-values.tex", summary)
    print(f"Wrote temporal-expectation figures and report values to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.results, args.output)
