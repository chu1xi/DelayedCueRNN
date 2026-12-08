"""Draw the task and extension figures, and generate quantitative LaTeX tables."""

import argparse
from pathlib import Path

import numpy as np
from reportlab.lib.colors import HexColor
from reportlab.pdfgen.canvas import Canvas

from .io import indexed, load_config
from .plot import (Axis, GRID, HEIGHT, INK, MUTED, OCHRE, SLATE, TEAL, WIDTH,
                   bounds_and_ticks, legend, text)
from .report_values import number
from .timing_stats import IDEAL

REGIMES = ("fixed", "variable")
COLORS = (OCHRE, TEAL)


def task_diagram(path):
    c = Canvas(str(path), pagesize=(560, 175), invariant=True)
    c.setTitle("One shared history, two late rules")
    text(c, 8, 154, "Phase 1", 11, bold=True)
    text(c, 227, 154, "Blank interval", 11, bold=True)
    text(c, 377, 154, "Phase 2", 11, bold=True)
    for left, right, color in ((9, 198, OCHRE), (227, 348, SLATE), (377, 550, TEAL)):
        c.setStrokeColor(color)
        c.setLineWidth(2)
        c.line(left, 146, right, 146)
    text(c, 8, 131, "6 pulses per stream", 9, MUTED)
    text(c, 227, 131, "g steps, zero input", 9, MUTED)
    text(c, 377, 131, "6 new pulses per stream", 9, MUTED)
    text(c, 8, 110, "First cue: use A", 12, INK, True)
    text(c, 227, 110, "State evolves", 12, INK, True)
    text(c, 377, 110, "Late cue: use B + rule", 12, INK, True)
    text(c, 8, 92, "Observe A and B. Report A.", 9)
    text(c, 227, 92, "Rule still unknown.", 9)
    text(c, 377, 92, "Evidence in B contributes now.", 9)
    c.setFillColor(HexColor("#F2F5F6"))
    c.roundRect(8, 9, 542, 64, 4, fill=1, stroke=0)
    text(c, 19, 55, "Same evidence and same first decision", 10, bold=True)
    text(c, 19, 36, "Prospective", 9.5, OCHRE, True)
    text(c, 105, 36, "old A + new B", 10)
    text(c, 294, 36, "Retrospective", 9.5, TEAL, True)
    text(c, 394, 36, "old B + new B", 10)
    text(c, 19, 17, "Switch trial illustrated. Final signed sum is normalized by the square root of two.", 8, MUTED)
    c.save()


def values_by_gap(index, seeds, gaps, regime, key):
    return np.array([[float(index[str(s), regime, str(g)][key]) for s in seeds] for g in gaps])


def primary_figure(path, cfg, rows, main_pairs, local_pairs):
    gaps, seeds = cfg["test_gaps"], cfg["seeds"]
    c = Canvas(str(path), pagesize=(WIDTH, HEIGHT), invariant=True)
    c.setTitle("Rule-dependent input sensitivity at new cue times")
    curves = [values_by_gap(rows, seeds, gaps, group, "input_d") for group in REGIMES]
    limits, ticks = bounds_and_ticks(np.stack(curves), -0.05, 0.80, 0.25)
    a = Axis(c, 44, 216, (0, max(gaps) + 1), limits)
    a.frame("A", "Influence of old evidence", "Input D (output per SD of old evidence)",
            ticks, lambda v: f"{v:.2f}")
    a.series([min(gaps), max(gaps)], [IDEAL, IDEAL], SLATE, width=0.8, dashed=True)
    for by_gap, color in zip(curves, COLORS):
        a.series(gaps, by_gap.mean(axis=1), color)
        for g, observations in zip(gaps, by_gap):
            a.mean_sd(g, observations, color, hollow=color == OCHRE)
    for g in sorted(set([2, 4, 8, 12, 16, max(gaps)]) & set(gaps)):
        a.category(g, str(g))
    text(c, 151, 29, "Blank interval (steps)", size=8.4, align="center")
    legend(c, (("Fixed 8", OCHRE, 59), ("Variable", TEAL, 68)), 48, 14)
    text(c, 173, 14, "Dashed: ideal", 8, MUTED)

    error = np.array([[float(main_pairs[str(s),]["fixed_error"]),
                       float(local_pairs[str(s),]["specialist_error"]),
                       float(main_pairs[str(s),]["variable_error"])] for s in seeds])
    yrange, yticks = bounds_and_ticks(error, 0, 0.30, 0.10)
    b = Axis(c, 326, 209, (-0.28, 2.28), yrange)
    b.frame("B", "Error at four unseen gaps", "E = mean absolute departure from ideal D",
            yticks, lambda v: f"{v:.1f}")
    for i, observations in enumerate(error):
        jitter = (i - (len(seeds) - 1) / 2) * 0.008
        xs = np.arange(3) + jitter
        b.series(xs, observations, SLATE, width=0.6, alpha=0.40)
        for x, y, color in zip(xs, observations, (OCHRE, SLATE, TEAL)):
            b.point(x, y, color, radius=1.9)
    for j, (name, color) in enumerate(zip(("Fixed 8", "Adjacent\nspecialists", "Variable"),
                                          (OCHRE, SLATE, TEAL))):
        b.mean_sd(j, error[:, j], color, hollow=True)
        b.category(j, name)
    text(c, 328, 15, "Lines connect matched initializations.", 8, MUTED)
    text(c, 44, 2, f"n = {len(seeds)} paired seeds. Held-out gaps: 2, 4, 12 and 14. Bars: between-seed SD.",
         7.8, MUTED)
    c.save()


def readout_figure(path, cfg, rows):
    seeds, gaps = cfg["seeds"], cfg["test_gaps"]
    c = Canvas(str(path), pagesize=(WIDTH, HEIGHT), invariant=True)
    c.setTitle("Native decision and assisted readout of the same evidence")
    for j, regime in enumerate(REGIMES):
        a = Axis(c, 44 + j * 277, 214, (0, max(gaps)+1), (45, 105))
        title = "Fixed at 8 steps" if regime == "fixed" else "Variable: 1, 5, 11, 15 steps"
        a.frame("AB"[j], title, "Retrospective switch accuracy (%)",
                [50, 60, 70, 80, 90, 100], lambda v: str(v))
        for key, color, dashed in (("retro_acc", TEAL, False), ("assisted_retro_acc", SLATE, True)):
            arr = 100 * values_by_gap(rows, seeds, gaps, regime, key)
            a.series(gaps, arr.mean(axis=1), color, dashed=dashed)
            for g, items in zip(gaps, arr):
                a.mean_sd(g, items, color, hollow=dashed)
        for g in sorted(set([2, 4, 8, 12, 16, max(gaps)]) & set(gaps)):
            a.category(g, str(g))
        text(c, a.left + a.width/2, 29, "Blank interval (steps)", 8.4, align="center")
        legend(c, (("Network choice", TEAL, 97), ("Assisted readout", SLATE, 1)), a.left, 14)
    text(c, 44, 2, f"n = {len(seeds)} seeds. Same trials for both readouts. Bars: between-seed SD.", 7.8, MUTED)
    c.save()


def report_values(path, cfg, main_pairs, local_pairs, frozen, main_stats, local_stats, gap_table):
    seeds = [str(x) for x in cfg["seeds"]]
    values = {}
    for tag, stats in (("Main", main_stats), ("Local", local_stats)):
        values[tag+"Difference"] = f"{stats['mean_reduction']:.3f}"
        interval = stats["percentile95"]
        values[tag+"Interval"] = ("---" if interval is None else
                                  f"[{interval[0]:.3f}, {interval[1]:.3f}]")
        values[tag+"Positive"] = str(stats["positive"])

    def column(table, key, scale=1):
        return np.array([float(table[s,][key]) for s in seeds]) * scale

    def stats_text(series, digits):
        sd = float(series.std(ddof=1)) if len(series) > 1 else None
        return number(float(series.mean()), sd, digits)

    for prefix, group in (("Fixed", "fixed"), ("Mixed", "variable")):
        for macro, key, scale, digits in (
            ("Error", "error", 1, 3), ("Accuracy", "retro_acc", 100, 1),
            ("State", "state_d", 1, 3), ("Relevant", "state_d_relevant", 1, 3),
            ("Stay", "state_d_stay", 1, 3), ("Sham", "sham_abs_d", 1, 3),
            ("Decode", "old_irrelevant_r2", 1, 3), ("Assisted", "assisted_retro_acc", 100, 1),
        ):
            values[prefix + macro] = stats_text(column(main_pairs, group+"_"+key, scale), digits)
    values["LocalError"] = stats_text(column(local_pairs, "specialist_error"), 3)
    values["LocalAccuracy"] = stats_text(column(local_pairs, "specialist_retro_acc", 100), 1)
    values["GainAccuracy"] = stats_text(column(main_pairs, "paired_accuracy_gain_pp"), 2)
    values["SeedPairs"] = str(len(seeds))
    values["TrialTiming"] = f"{cfg['test_trials']:,}"
    values["CalTiming"] = f"{cfg['calibration_trials']:,}"
    values["SeedNumbers"] = ", ".join(seeds)
    rows = []
    for seed in seeds:
        m, local = main_pairs[seed,], local_pairs[seed,]
        data = [seed] + [f"{float(v):.3f}" for v in
                         (m["fixed_error"], local["specialist_error"], m["variable_error"])]
        data.extend(f"{float(v):.4f}" for v in (m["paired_reduction"], local["paired_reduction"]))
        rows.append(" & ".join(data) + r" \\")
    values["PairedRows"] = "\n" + "\n".join(rows) + "\n"
    ref_rows = []
    for gap in (1, 16):
        r = frozen["reference", str(gap)]
        ref_rows.append(" & ".join([str(gap)] + [f"{float(r[k+'_mean']):.3f}" for k in
                        ("old_irrelevant_r2", "input_d", "state_pro", "state_retro")]
                        + [f"{100*float(r[k+'_mean']):.1f}" for k in
                           ("retro_acc", "assisted_retro_acc")]) + r" \\")
    values["RefRows"] = "\n" + "\n".join(ref_rows) + "\n"
    for tag, regime in (("Fix", "fixed"), ("Var", "variable")):
        r = gap_table[regime, str(max(cfg["test_gaps"]))]
        values[tag + "FarD"] = f"{float(r['input_d_mean']):.3f}"
        values[tag + "FarAcc"] = f"{100*float(r['retro_acc_mean']):.1f}"
        familiar = gap_table[regime, str(cfg["training_gap"])]
        values[tag + "CenterAcc"] = f"{100*float(familiar['retro_acc_mean']):.1f}"
    path.write_text("% Generated from experiment outputs by study.timing_figures.\n"
                    + "\n".join(r"\newcommand{\%s}{%s}" % (name, value)
                                for name, value in values.items()) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", type=Path, required=True)
    parser.add_argument("--frozen", type=Path, required=True)
    parser.add_argument("--specialists", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    figures = args.output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.timing / "config.json")
    rows = indexed(args.timing / "by_seed_gap.csv", ("seed", "regime", "gap"))
    main_pairs = indexed(args.timing / "paired_by_seed.csv", ("seed",))
    local_pairs = indexed(args.specialists / "paired_by_seed.csv", ("seed",))
    frozen = indexed(args.frozen / "by_gap.csv", ("regime", "gap"))
    gap_table = indexed(args.timing / "by_gap.csv", ("regime", "gap"))
    task_diagram(figures / "task.pdf")
    primary_figure(figures / "timing_effect.pdf", cfg, rows, main_pairs, local_pairs)
    readout_figure(figures / "timing_readout.pdf", cfg, rows)
    report_values(args.output / "timing-values.tex", cfg, main_pairs, local_pairs, frozen,
                  load_config(args.timing / "primary.json"),
                  load_config(args.specialists / "contrast.json"), gap_table)
    print(f"Wrote task and timing figures plus timing-values.tex to {args.output}")


if __name__ == "__main__":
    main()
