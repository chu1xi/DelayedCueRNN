"""Run the course project or rebuild the report's numerical material from saved tables."""

import argparse
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def study(module, *args):
    subprocess.run([sys.executable, "-m", "study." + module, *map(str, args)], cwd=ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("quick", "full", "report", "followup", "behavior", "match-rt",
                                         "directions", "replicate-directions", "components", "strategy"))
    parser.add_argument("--output", required=True, type=Path, help="A new output directory")
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    bundled = ROOT / "results"
    baseline = bundled / "formal"
    frozen = bundled / "frozen_timing"
    timing = bundled / "timing"
    specialists = bundled / "specialists"
    followup = bundled / "followup"
    model = bundled / "expectation_rnn"
    behavior = out / "behavior_bridge"
    cfg = ROOT / "configs"
    report = out / "report"
    report.mkdir()
    directions = out / "directions"
    replication = out / "directions_replication"
    components = out / "components"
    if args.mode == "components":
        study("components", "--output", components)
        study("components_report", "--results", components, "--output", report)
        print(f"Timing and cue components, matched controls and their report figure are ready in {out}.")
        return
    if args.mode == "directions":
        study("directions", "--network", bundled / "match_rt_network", "--fit", bundled / "match_rt_fit",
              "--output", directions)
        study("directions_report", "--results", directions, "--output", report)
        print(f"Frozen-network direction controls and their figure are ready in {out}.")
        return
    if args.mode == "replicate-directions":
        study("directions_replication", "--donor", bundled / "match_rt_network", "--fit", bundled / "match_rt_fit",
              "--output", replication)
        study("directions_replication_report", "--original", bundled / "directions",
              "--replication", replication / "directions", "--output", report)
        print(f"Independent training-seed replication and its figure are ready in {out}.")
        return
    if args.mode == "full":
        baseline = out / "baseline"
        study("run", "--config", cfg / "formal.json", "--plan", ROOT / "docs/protocol.md",
              "--output", baseline)
        study("delay_probe", "--results", baseline, "--output", baseline / "exploratory")
        frozen = out / "frozen_timing"
        study("timing", "frozen", "--results", baseline, "--output", frozen)
    if args.mode in ("quick", "full"):
        timing, specialists = out / "timing", out / "specialists"
        config = "timing_quick.json" if args.mode == "quick" else "timing.json"
        study("timing", "train", "--config", cfg / config, "--output", timing)
        study("specialists", "--paired-run", timing, "--output", specialists)
    if args.mode in ("quick", "full", "followup"):
        followup = out / "followup"
        study("followup", "--paired-run", timing, "--specialists", specialists, "--output", followup)
    strategy = out / "strategy"
    study("strategy", "--timing", timing, "--followup", followup, "--output", strategy)
    study("strategy_report", "--results", strategy, "--output", report)
    if args.mode == "strategy":
        print(f"Rule-conflict choices, evidence weights and their report figure are ready in {out}.")
        return
    if args.mode in ("quick", "full", "behavior"):
        model = out / "expectation_rnn"
        config = "behavior_bridge_quick.json" if args.mode == "quick" else "behavior_bridge.json"
        study("expectation_rnn", "--config", cfg / config, "--output", model)
    study("behavior_stats", "--model", model, "--output", behavior)
    match = bundled / "match_rt_network"
    if args.mode in ("quick", "full", "match-rt"):
        match = out / "match_rt_network"
        config = "match_rt_quick.json" if args.mode == "quick" else "match_rt.json"
        study("match_rt_rnn", "--config", cfg / config, "--output", match)
    fit, validation = out / "match_rt_fit", out / "match_rt_validation"
    study("match_rt_fit", "--model", match, "--output", fit)
    study("match_rt_score", "--fit", fit, "--output", validation)
    study("match_rt_sensitivity", "--network", match, "--fit", fit, "--output", validation)
    if args.mode in ("quick", "full", "match-rt"):
        flags = ["--quick"] if args.mode == "quick" else []
        study("directions", "--network", match, "--fit", fit, "--output", directions, *flags)
        study("directions_replication", "--donor", match, "--fit", fit, "--output", replication, *flags)
        study("components", "--original", match, "--replication", replication, "--fit", fit,
              "--output", components, *flags)
    else:
        study("directions_stats", "--source", bundled / "directions", "--output", directions)
        study("directions_stats", "--source", bundled / "directions_replication" / "directions",
              "--output", replication / "directions")
        study("components_stats", "--source", bundled / "components", "--output", components)
    if args.mode != "quick":
        for name in ("main.tex", "references.bib", "course.bst", "build_report.py"):
            shutil.copyfile(ROOT / "report" / name, report / name)
        study("plot", "--results", baseline, "--output", report / "figures")
        study("report_values", "--results", baseline, "--output", report / "generated.tex")
    study("timing_figures", "--timing", timing, "--frozen", frozen,
          "--specialists", specialists, "--output", report)
    study("followup_report", "--results", followup, "--output", report)
    study("behavior_report", "--results", behavior, "--output", report)
    study("match_rt_report", "--validation", validation, "--network", match, "--fit", fit, "--output", report)
    study("directions_report", "--results", directions, "--output", report)
    study("directions_replication_report", "--original", directions, "--replication", replication / "directions",
          "--output", report)
    study("components_report", "--results", components, "--output", report)
    if args.mode == "quick":
        print(f"Quick run complete. See {timing / 'primary.json'}, {behavior / 'summary.json'} and {report / 'figures'}")
    else:
        print(f"Report source and numerical inputs are ready in {report}.")


if __name__ == "__main__":
    main()
