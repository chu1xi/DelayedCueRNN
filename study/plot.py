"""Draw the vector result figures from a run's seed-level CSVs."""

import argparse
import math
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor, white
from reportlab.pdfgen.canvas import Canvas

from .io import indexed, load_config

INK = HexColor("#172C40")
MUTED = HexColor("#526A7E")
GRID = HexColor("#D8E3EB")
TEAL = HexColor("#007E87")
OCHRE = HexColor("#AC5B14")
SLATE = HexColor("#657890")
INDIGO = HexColor("#4D5DAA")
WIDTH, HEIGHT = 560, 250


def text(canvas, x, y, label, size=9, color=INK, bold=False, align="left"):
    canvas.setFillColor(color)
    canvas.setFont("Helvetica-Bold" if bold else "Helvetica", size)
    draw = {"left": canvas.drawString, "right": canvas.drawRightString,
            "center": canvas.drawCentredString}[align]
    draw(x, y, label)


class Axis:
    def __init__(self, canvas, left, width, x_range, y_range):
        self.canvas = canvas
        self.left, self.width = left, width
        self.bottom, self.height = 55, 153
        self.x_min, self.x_max = x_range
        self.y_min, self.y_max = y_range

    def xy(self, x, y):
        return (self.left + self.width * (x - self.x_min) / (self.x_max - self.x_min),
                self.bottom + self.height * (y - self.y_min) / (self.y_max - self.y_min))

    def frame(self, letter, title, unit, ticks, label_format):
        c = self.canvas
        text(c, self.left - 35, 237, letter, size=12, bold=True)
        text(c, self.left - 17, 237, title, size=10.3, bold=True)
        text(c, self.left - 17, 222, unit, size=8.8, color=MUTED)
        for tick in ticks:
            x, y = self.xy(self.x_min, tick)
            c.setStrokeColor(MUTED if abs(tick) < 1e-8 else GRID)
            c.setLineWidth(0.65)
            c.line(x, y, x + self.width, y)
            text(c, x - 6, y - 3, label_format(tick), size=8, color=MUTED, align="right")
        c.setStrokeColor(MUTED)
        c.line(self.left, self.bottom, self.left + self.width, self.bottom)

    def category(self, value, label):
        x, _ = self.xy(value, self.y_min)
        for line, part in enumerate(label.split("\n")):
            text(self.canvas, x, self.bottom - 13 - 10 * line, part, size=8.2, align="center")

    def series(self, xs, ys, color, width=1.4, alpha=1, dashed=False):
        c = self.canvas
        c.saveState()
        c.setStrokeColor(color)
        c.setStrokeAlpha(alpha)
        c.setLineWidth(width)
        if dashed:
            c.setDash(3, 2)
        path = c.beginPath()
        path.moveTo(*self.xy(xs[0], ys[0]))
        for x, y in zip(xs[1:], ys[1:]):
            path.lineTo(*self.xy(x, y))
        c.drawPath(path)
        c.restoreState()

    def point(self, x, y, color, radius=2.3, alpha=1, hollow=False):
        c = self.canvas
        c.saveState()
        c.setStrokeColor(color)
        c.setFillColor(white if hollow else color)
        c.setFillAlpha(alpha)
        c.setLineWidth(0.95)
        c.circle(*self.xy(x, y), radius, stroke=int(hollow), fill=1)
        c.restoreState()

    def mean_sd(self, x, values, color, hollow=False):
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
        cx, low = self.xy(x, mean - sd)
        _, high = self.xy(x, mean + sd)
        self.canvas.setStrokeColor(color)
        self.canvas.setLineWidth(1.1)
        self.canvas.line(cx, low, cx, high)
        for y in (low, high):
            self.canvas.line(cx - 3, y, cx + 3, y)
        self.point(x, mean, color, radius=3, hollow=hollow)


def bounds_and_ticks(values, lower, upper, step):
    lo = math.floor(min(lower, float(np.min(values))) / step) * step
    hi = math.ceil(max(upper, float(np.max(values))) / step) * step
    return (lo, hi), np.arange(lo, hi + 0.5 * step, step)


def legend(canvas, items, start, y):
    x = start
    for label, color, width in items:
        canvas.setFillColor(color)
        canvas.circle(x, y + 2.7, 2.4, stroke=0, fill=1)
        text(canvas, x + 7, y, label, size=8.2, color=MUTED)
        x += width


def create_mechanism_figure(destination, cfg, interventions, contrasts):
    g = str(cfg["training_gap"])
    seeds = [str(seed) for seed in cfg["seeds"]]
    rules = ("prospective", "retrospective")
    colors = (TEAL, OCHRE)
    axes = ("old_irrelevant", "old_relevant")
    slope = np.array([
        [[float(interventions[s, g, "1", r, a]["slope"]) for r in rules] for s in seeds]
        for a in axes
    ])
    effects = np.array([[
        float(contrasts[s, g, "1"]["d_irrelevant"]),
        float(contrasts[s, g, "1"]["sham_abs_d_irrelevant"]),
        float(contrasts[s, g, "0"]["d_irrelevant"]),
    ] for s in seeds])

    c = Canvas(str(destination), pagesize=(WIDTH, HEIGHT), invariant=True)
    c.setTitle("Selective reuse of old evidence after a delayed rule cue")
    y_range, ticks = bounds_and_ticks(slope, -0.17, 0.81, 0.25)
    a = Axis(c, 44, 205, (-0.38, 1.38), y_range)
    a.frame("A", "State edit by rule after a switch", "Slope S (output per SD of prefix evidence)",
            ticks, lambda value: f"{value:.2f}")
    offsets = np.linspace(-0.035, 0.035, len(seeds)) if len(seeds) > 1 else [0]
    for data, color, shift in zip(slope, colors, (-0.075, 0.075)):
        for points, jitter in zip(data, offsets):
            xs = (shift + jitter, 1 + shift + jitter)
            a.series(xs, points, color, alpha=0.38, width=0.65)
            for x, value in zip(xs, points):
                a.point(x, value, color, alpha=0.7)
        for r in range(2):
            a.mean_sd(r + shift, data[:, r], color, hollow=True)
    a.category(0, "Prospective")
    a.category(1, "Retrospective")
    legend(c, (("Old irrelevant", TEAL, 94), ("Old relevant", OCHRE, 0)), 61, 23)

    y_range, ticks = bounds_and_ticks(effects, -0.18, 0.81, 0.25)
    b = Axis(c, 322, 218, (-0.55, 2.55), y_range)
    b.frame("B", "Specificity of the old-irrelevant edit", "Rule difference D (same units as S)",
            ticks, lambda value: f"{value:.2f}")
    b_colors = (TEAL, SLATE, INDIGO)
    for points, jitter in zip(effects, offsets):
        xs = np.arange(3) + jitter
        b.series(xs, points, SLATE, alpha=0.4, width=0.65)
        for x, value, color in zip(xs, points, b_colors):
            b.point(x, value, color, alpha=0.75)
    for j, label in enumerate(("Switch\nDirected D", "Switch\nRandom |D|", "Stay\nDirected D")):
        b.category(j, label)
        b.mean_sd(j, effects[:, j], b_colors[j], hollow=True)
    gap_unit = "step" if g == "1" else "steps"
    text(c, 44, 5, f"Gap {g} {gap_unit}.  n = {len(seeds)} seeds, "
         f"{cfg['test_trials']:,} paired trials per seed. Hollow markers show mean +/- SD.",
         size=8, color=MUTED)
    c.save()


def create_delay_figure(destination, cfg, performance, contrasts):
    gaps = cfg["test_gaps"]
    seeds = [str(seed) for seed in cfg["seeds"]]
    conditions = (("full", "retrospective"), ("gated", "retrospective"), ("full", "prospective"))
    accuracy = np.array([
        [[100 * float(performance[s, model, str(g), "1", rule]["accuracy"]) for s in seeds]
         for g in gaps] for model, rule in conditions
    ])
    metrics = ("d_irrelevant", "d_relevant", "sham_abs_d_irrelevant")
    effects = np.array([
        [[float(contrasts[s, str(g), "1"][metric]) for s in seeds] for g in gaps]
        for metric in metrics
    ])
    c = Canvas(str(destination), pagesize=(WIDTH, HEIGHT), invariant=True)
    c.setTitle("Cue-delay generalization on the same held-out trials")
    y_range, ticks = bounds_and_ticks(accuracy, 59, 100, 10)
    x_range = (0, max(gaps) + 1)
    a = Axis(c, 44, 217, x_range, y_range)
    a.frame("A", "Final decisions in switched trials", "Accuracy (%)", ticks, lambda v: f"{v:.0f}")
    y_range, ticks = bounds_and_ticks(effects, -0.76, 0.76, 0.25)
    b = Axis(c, 322, 218, x_range, y_range)
    b.frame("B", "Persistence of the editing effects", "Rule difference D (output per SD)",
            ticks, lambda value: f"{value:.2f}")
    for panel, data, colors in ((a, accuracy, (TEAL, SLATE, INDIGO)),
                                (b, effects, (TEAL, OCHRE, SLATE))):
        for points, color in zip(data, colors):
            dashed = color == SLATE
            panel.series(gaps, points.mean(axis=1), color, dashed=dashed)
            for g, by_seed in zip(gaps, points):
                panel.mean_sd(g, by_seed, color, hollow=dashed)
        for g in gaps:
            panel.category(g, str(g))
        text(c, panel.left + panel.width / 2, 29, "Blank interval (model steps)",
             size=8.4, align="center")
    legend(c, (("Full retro", TEAL, 60), ("Gated retro", SLATE, 71),
               ("Full pro", INDIGO, 0)), 45, 14)
    legend(c, (("Old irrelevant", TEAL, 83), ("Old relevant", OCHRE, 72),
               ("Random |D|", SLATE, 0)), 323, 14)
    text(c, 44, 2, f"n = {len(seeds)} seeds, {cfg['test_trials']:,} paired trials per seed. "
         f"Mean +/- SD. Networks trained with gap = {cfg['training_gap']}.",
         size=7.8, color=MUTED)
    c.save()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.results / "config.json")
    interventions = indexed(args.results / "intervention_by_seed.csv",
                            ("seed", "gap", "switch", "rule", "axis"))
    contrasts = indexed(args.results / "contrasts_by_seed.csv", ("seed", "gap", "switch"))
    performance = indexed(args.results / "performance_by_seed.csv",
                          ("seed", "model", "gap", "switch", "rule"))
    create_mechanism_figure(args.output / "mechanism.pdf", cfg, interventions, contrasts)
    create_delay_figure(args.output / "delay.pdf", cfg, performance, contrasts)
    print(f"Wrote mechanism.pdf and delay.pdf to {args.output}")


if __name__ == "__main__":
    main()
