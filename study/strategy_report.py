"""Draw the switch-trial evidence weights and conflict choices for the report."""
import argparse
import math
from pathlib import Path

import numpy as np
from reportlab.pdfgen.canvas import Canvas

from .io import load_config, read_rows
from .match_rt_report import error_bar
from .plot import Axis, HEIGHT, INK, MUTED, OCHRE, SLATE, TEAL, WIDTH, legend, text
from .timing_stats import IDEAL


RULE = "retrospective"
REGIMES = (("fixed", OCHRE), ("variable", TEAL))
WEIGHTS = (("beta_first", "Initially used\nprefix", 0.0),
           ("beta_other", "Now required\nprefix", IDEAL),
           ("beta_late", "Selected\nsuffix", IDEAL))


def figure(path, summary):
    results = summary["timing"]
    c = Canvas(str(path), pagesize=(WIDTH, HEIGHT), invariant=True)
    c.setTitle("Use of old and new evidence on retrospective switch trials")
    endpoints = [x for regime, _ in REGIMES for key, _, _ in WEIGHTS
                 for stat in [results[regime]["heldout"][RULE][key]]
                 for x in (stat["ci95"] or [stat["mean"]])]
    low = math.floor(min(-0.25, min(endpoints)) * 4) / 4
    high = math.ceil(max(0.80, max(endpoints)) * 4) / 4
    a = Axis(c, 45, 207, (-0.48, 2.48), (low, high))
    a.frame("A", "Which evidence enters the output?", "Output weight per unit of evidence",
            np.arange(low, high + .01, .25), lambda v: f"{v:.2f}")
    for i, (key, label, target) in enumerate(WEIGHTS):
        a.series([i-.24, i+.24], [target, target], INK, width=.85, dashed=True)
        for (regime, color), offset in zip(REGIMES, (-.1, .1)):
            error_bar(a, i+offset, results[regime]["heldout"][RULE][key], color)
        a.category(i, label)
    legend(c, (("Fixed", OCHRE, 53), ("Variable", TEAL, 0)), 43, 13)
    text(c, 171, 13, "Dashed: ideal weight", 7.7, MUTED)

    scored = summary["blocks"]["timing"]
    gaps = sorted(set(scored["heldout"] + scored["anchor"]))
    b = Axis(c, 327, 205, (min(gaps)-1, max(gaps)+1), (0, 1))
    b.frame("B", "When the rules disagree", "Retrospective choices correct (%)",
            (0, .25, .5, .75, 1), lambda v: f"{v*100:.0f}")
    b.series([min(gaps)-1, max(gaps)+1], [.5, .5], SLATE, width=.9, dashed=True)
    for (regime, color), shift in zip(REGIMES, (-.14, .14)):
        values = [results[regime][str(g)][RULE]["conflict_acc"] for g in gaps]
        positions = [g + shift for g in gaps]
        b.series(positions, [v["mean"] for v in values], color, width=1.1)
        for g, value in zip(positions, values):
            error_bar(b, g, value, color)
    for g in gaps:
        b.category(g, str(g))
    text(c, 430, 29, "Cue time (steps)", 8.2, align="center")
    text(c, 310, 13, "Dashed: population prediction using the suffix alone", 7.7, MUTED)
    c.save()


def formatted(stat, digits, scale=1):
    return f"{stat['mean'] * scale:.{digits}f}"


def interval(stat, digits, scale=1):
    if stat["ci95"] is None:
        return "---"
    return "[" + ", ".join(f"{v * scale:.{digits}f}" for v in stat["ci95"]) + "]"


def macros(path, summary, perturb, rows):
    fix = summary["timing"]["fixed"]["heldout"][RULE]
    var = summary["timing"]["variable"]["heldout"][RULE]
    contrast = summary["contrasts"]["variable_minus_fixed"]["heldout"][RULE]
    before = summary["followup"]["native"]["heldout"][RULE]
    shifted = summary["followup"]["mean"]["heldout"][RULE]
    change = summary["contrasts"]["mean_minus_native"]["heldout"][RULE]
    fixed_slope = perturb["effects"]["fixed"]["heldout"][RULE]
    distinct = [r for r in rows if r["source"] == "timing" and r["condition"] == "fixed"
                and r["rule"] == RULE and int(r["gap"]) == summary["blocks"]["timing"]["heldout"][0]]
    vals = dict(Stimuli=f"{sum(int(r['n']) for r in distinct):,}",
                ConflictN=f"{sum(int(r['n_conflict']) for r in distinct):,}")
    for suffix, key in (("First", "beta_first"), ("Other", "beta_other"), ("Late", "beta_late")):
        vals["Fix"+suffix] = formatted(fix[key], 3)
    vals["VarOther"] = formatted(var["beta_other"], 3)
    vals["FixAcc"] = formatted(fix["acc"], 1, 100)
    vals["VarAcc"] = formatted(var["acc"], 1, 100)
    vals["FixConflict"] = formatted(fix["conflict_acc"], 1, 100)
    vals["Diff"] = formatted(contrast["beta_other"], 3)
    vals["DiffCI"] = interval(contrast["beta_other"], 3)
    vals["DiffPos"] = str(contrast["beta_other"]["positive"])
    vals["Seeds"] = str(len(summary["seeds"]))
    vals["AnchorOther"] = formatted(summary["timing"]["fixed"]["anchor"][RULE]["beta_other"], 3)
    vals["OtherPert"] = formatted(fixed_slope["other"], 3)
    vals["LatePert"] = formatted(fixed_slope["late"], 3)
    vals["MoveOld"] = formatted(change["beta_other"], 3)
    vals["MoveOldCI"] = interval(change["beta_other"], 3)
    vals["BiasBefore"] = formatted(before["abs_intercept"], 3)
    vals["BiasAfter"] = formatted(shifted["abs_intercept"], 3)
    vals["MoveConflict"] = formatted(change["conflict_acc"], 1, 100)
    vals["MoveConflictCI"] = interval(change["conflict_acc"], 1, 100)
    table = []
    for label, stats, prefix in (("固定时长网络", fix, ""), ("可变时长网络", var, ""),
                                 ("只用后段", fix, "late_"), ("总按前瞻", fix, "always_pro_")):
        fields = [formatted(stats[prefix+k], 1, 100) for k in ("acc", "agree_acc", "conflict_acc")]
        both = "0.0" if prefix else formatted(stats["both_conflict_acc"], 1, 100)
        table.append(" & ".join([label, *fields, both]) + r" \\")
    vals["Rows"] = "\n" + "\n".join(table) + "\n"
    path.write_text("% Derived from the archived trials, seed-paired estimates and replay.\n" +
                    "\n".join(r"\newcommand{\St" + name + "}{" + v + "}" for name, v in vals.items()) +
                    "\n", encoding="utf8")


def build(results, output):
    summary = load_config(results / "summary.json")
    perturbation = load_config(results / "perturbation_summary.json")
    figures = output / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    figure(figures / "strategy.pdf", summary)
    macros(output / "strategy-values.tex", summary, perturbation, read_rows(results / "by_seed_gap.csv"))
    print(f"Wrote switch-trial evidence weights and rule-conflict results to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.results, args.output)
