"""Emit the report's numerical macros and seed table from the run's CSVs."""

import argparse
from pathlib import Path

import numpy as np

from .io import indexed, load_config, read_rows


def number(mean, sd, digits=3, percent=False):
    value = f"{mean:.{digits}f}" + (
        rf"\pm{sd:.{digits}f}" if sd is not None else ""
    )
    return r"\ensuremath{" + (rf"({value})\,\%" if percent else value) + "}"


def summary(row, metric, scale=1, digits=3, percent=False):
    sd = row[f"{metric}_sd"]
    return number(float(row[f"{metric}_mean"]) * scale,
                  float(sd) * scale if sd else None, digits, percent)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run = args.results
    cfg = load_config(run / "config.json")
    ps = indexed(run / "performance_summary.csv", ("model", "gap", "switch", "rule"))
    ix = indexed(run / "intervention_summary.csv", ("gap", "switch", "rule", "axis"))
    cx = indexed(run / "contrasts_summary.csv", ("gap", "switch"))
    performance = indexed(run / "performance_by_seed.csv", ("seed", "model", "gap", "switch", "rule"))
    contrasts = indexed(run / "contrasts_by_seed.csv", ("seed", "gap", "switch"))
    decoders = read_rows(run / "decoders_by_seed.csv")
    exploration = indexed(run / "exploratory" / "delay_probe_summary.csv", ("gap",))
    delays = [str(g) for g in cfg["test_gaps"]]
    g = str(cfg["training_gap"])
    primary = cx[g, "1"]

    values = {
        "SeedCount": str(len(cfg["seeds"])),
        "TrialCount": f"{cfg['test_trials']:,}",
        "CalibrationCount": f"{cfg['calibration_trials']:,}",
        "ModelWidth": str(cfg["hidden"]),
        "UpdateCount": f"{cfg['updates']:,}",
        "RunSeconds": f"{load_config(run / 'runtime.json')['seconds']:.1f}",
        "MainD": summary(primary, "d_irrelevant"),
        "MainRelevantD": summary(primary, "d_relevant"),
        "MainSham": summary(primary, "sham_abs_d_irrelevant"),
        "MainStayD": summary(cx[g, "0"], "d_irrelevant"),
        "MainGain": summary(primary, "accuracy_gain_pp", digits=2),
        "FullRetro": summary(ps["full", g, "1", "retrospective"], "accuracy", 100, 2, True),
        "GatedRetro": summary(ps["gated", g, "1", "retrospective"], "accuracy", 100, 2, True),
        "OracleGated": summary(ps["oracle_gated", g, "1", "retrospective"], "accuracy", 100, 2, True),
        "FullPro": summary(ps["full", g, "1", "prospective"], "accuracy", 100, 2, True),
        "GatedPro": summary(ps["gated", g, "1", "prospective"], "accuracy", 100, 2, True),
        "FullFirst": summary(ps["full", "-1", "-1", "initial"], "accuracy", 100, 2, True),
        "GatedFirst": summary(ps["gated", "-1", "-1", "initial"], "accuracy", 100, 2, True),
        "FullStayRetro": summary(ps["full", g, "0", "retrospective"], "accuracy", 100, 2, True),
        "GatedStayRetro": summary(ps["gated", g, "0", "retrospective"], "accuracy", 100, 2, True),
        "FullRetroRMSE": summary(ps["full", g, "1", "retrospective"], "rmse"),
        "GatedRetroRMSE": summary(ps["gated", g, "1", "retrospective"], "rmse"),
        "OldIrrelevantRetroS": summary(ix[g, "1", "retrospective", "old_irrelevant"], "slope"),
        "OldIrrelevantProS": summary(ix[g, "1", "prospective", "old_irrelevant"], "slope"),
    }
    for axis, label in (("old_relevant", "Rel"), ("old_irrelevant", "Irr")):
        for metric, name, scale, digits, percent in (
            ("initial_readout_slope", "FirstS", 1, 3, False),
            ("heldout_r2", "Probe", 1, 4, False),
            ("perturb_norm_ratio", "NormPct", 100, 2, True),
        ):
            by_seed = [
                np.mean([float(r[metric]) for r in decoders
                         if r["axis"] == axis and r["seed"] == str(seed)])
                for seed in cfg["seeds"]
            ]
            values[label + name] = number(
                scale * np.mean(by_seed), scale * np.std(by_seed, ddof=1), digits, percent
            )
    seed_rows = []
    for seed in map(str, cfg["seeds"]):
        c = contrasts[seed, g, "1"]
        f = 100 * float(performance[seed, "full", g, "1", "retrospective"]["accuracy"])
        m = 100 * float(performance[seed, "gated", g, "1", "retrospective"]["accuracy"])
        seed_rows.append(" & ".join([
            seed, f"{f:.2f}", f"{m:.2f}", f"{float(c['accuracy_gain_pp']):+.2f}",
            f"{float(c['d_irrelevant']):.3f}", f"{float(c['sham_abs_d_irrelevant']):.3f}",
            f"{float(contrasts[seed, delays[-1], '1']['d_irrelevant']):+.3f}",
        ]) + r" \\")
    gap_rows = []
    for gap in delays:
        r = cx[gap, "1"]
        gap_rows.append(" & ".join([
            gap,
            summary(r, "accuracy_gain_pp", digits=2),
            summary(r, "d_irrelevant"),
            summary(exploration[gap,], "old_irrelevant_r2", digits=4),
        ]) + r" \\")
    values["SeedTableRows"] = "\n" + "\n".join(seed_rows) + "\n"
    values["GapTableRows"] = "\n" + "\n".join(gap_rows) + "\n"
    args.output.write_text(
        "% Generated by python -m study.report_values. Edit the CSVs via the analysis pipeline.\n"
        + "\n".join(r"\newcommand{\%s}{%s}" % (name, value) for name, value in values.items())
        + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
