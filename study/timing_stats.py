"""Reconstruct schedule effects and paired uncertainty from saved trial arrays."""

import argparse
from pathlib import Path

import numpy as np

from .io import load_config, write_json, write_rows
from .metrics import group_stats
from .task import Pulses

IDEAL = 1 / np.sqrt(2)


def paired_uncertainty(diffs, bootstrap_seed=20261130, bootstrap_resamples=20000):
    diffs = np.asarray(diffs, dtype=np.float64)
    result = dict(n=len(diffs), mean_reduction=float(diffs.mean()),
                  positive=int((diffs > 0).sum()), bootstrap_seed=bootstrap_seed,
                  bootstrap_resamples=bootstrap_resamples, sd_reduction=None, percentile95=None)
    if len(diffs) > 1:
        rng = np.random.default_rng(result["bootstrap_seed"])
        means = rng.choice(diffs, size=(result["bootstrap_resamples"], len(diffs))).mean(axis=1)
        result["sd_reduction"] = float(diffs.std(ddof=1))
        result["percentile95"] = np.quantile(means, (0.025, 0.975)).tolist()
    return result


def scores_by_gap(seed, regime, pulses, target, raw, gaps):
    first = pulses.first_context
    index = np.arange(pulses.size)
    sums = pulses.prefix_sums()
    evidence = np.column_stack((sums[index, first], sums[index, 1 - first]))
    suffix = pulses.suffix.sum(axis=0) / np.sqrt(pulses.suffix.shape[0])
    post_switch = suffix[index, 1 - first]
    predictions = raw["prediction"]
    input_slopes = raw["input_slope"]
    state_slopes = raw["state_slope"]
    random_effects = raw["sham_d"]
    decoded = raw["decoded"]
    rows = []
    for g, gap in enumerate(gaps):
        # Within a switch, the old irrelevant stream is used under the retrospective rule.
        source = input_slopes[g, 1].astype(np.float64)
        edits = state_slopes[g].astype(np.float64)
        estimates = decoded[g]
        group_r2 = []
        for ctx in (0, 1):
            select = first == ctx
            actual = evidence[select].astype(np.float64)
            group_r2.append(1 - np.mean((estimates[select] - actual)**2, axis=0)
                            / np.var(actual, axis=0))
        relevant_r2, irrelevant_r2 = np.mean(group_r2, axis=0)
        native = predictions[g, 1]
        assisted = (estimates[:, 1] + post_switch) * IDEAL
        rows.append(dict(
            seed=seed, regime=regime, gap=gap, n=pulses.size,
            input_pro=float(source[0].mean()), input_retro=float(source[1].mean()),
            input_d=float((source[1] - source[0]).mean()),
            input_d_stay=float(np.mean(input_slopes[g, 0, 1] - input_slopes[g, 0, 0],
                                       dtype=np.float64)),
            state_pro=float(edits[1, 0, 1].mean()), state_retro=float(edits[1, 1, 1].mean()),
            state_d=float((edits[1, 1, 1] - edits[1, 0, 1]).mean()),
            state_d_relevant=float((edits[1, 1, 0] - edits[1, 0, 0]).mean()),
            state_d_stay=float((edits[0, 1, 1] - edits[0, 0, 1]).mean()),
            sham_abs_d=float(np.abs(random_effects[g]).mean(dtype=np.float64)),
            old_irrelevant_r2=float(irrelevant_r2), old_relevant_r2=float(relevant_r2),
            pro_acc=float(((native[0] >= 0) == (target[1, 0] >= 0)).mean()),
            retro_acc=float(((native[1] >= 0) == (target[1, 1] >= 0)).mean()),
            assisted_retro_acc=float(((assisted >= 0) == (target[1, 1] >= 0)).mean()),
        ))
    return rows


def paired_summary(rows, cfg, out):
    pairs = []
    for seed in cfg["seeds"]:
        summary = {"seed": seed}
        for regime in ("fixed", "variable"):
            subset = [r for r in rows if r["seed"] == seed and r["regime"] == regime
                      and r["gap"] in cfg["heldout_gaps"]]
            if len(subset) != len(cfg["heldout_gaps"]):
                raise ValueError(f"Missing held-out conditions for {seed} / {regime}")
            ds = [r["input_d"] for r in subset]
            summary[regime + "_error"] = float(np.mean(np.abs(np.asarray(ds) - IDEAL)))
            for key in ("retro_acc", "assisted_retro_acc", "old_irrelevant_r2", "state_d",
                        "state_d_relevant", "state_d_stay", "sham_abs_d", "input_d"):
                summary[regime + "_" + key] = float(np.mean([r[key] for r in subset]))
        summary["paired_reduction"] = summary["fixed_error"] - summary["variable_error"]
        summary["paired_accuracy_gain_pp"] = 100 * (summary["variable_retro_acc"]
                                                     - summary["fixed_retro_acc"])
        pairs.append(summary)
    write_rows(out / "paired_by_seed.csv", pairs)
    result = paired_uncertainty([r["paired_reduction"] for r in pairs])
    result.update(ideal=float(IDEAL), heldout_gaps=cfg["heldout_gaps"])
    write_json(out / "primary.json", result)


def summarize(results, out):
    cfg = load_config(results / "config.json")
    regimes = ("fixed", "variable") if "variable_gaps" in cfg else ("reference",)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for seed in cfg["seeds"]:
        run = results / "runs" / str(seed)
        with np.load(run / "test.npz", allow_pickle=False) as data:
            pulses = Pulses(data["prefix"], data["suffix"], data["first_context"])
            target = data["target"]
        for regime in regimes:
            with np.load(run / f"{regime}_trials.npz", allow_pickle=False) as raw:
                rows.extend(scores_by_gap(seed, regime, pulses, target, raw, cfg["test_gaps"]))
    write_rows(out / "by_seed_gap.csv", rows)
    metric_names = [key for key in rows[0] if key not in ("seed", "regime", "gap", "n")]
    write_rows(out / "by_gap.csv", group_stats(rows, ("regime", "gap"), metric_names))
    if "heldout_gaps" in cfg:
        paired_summary(rows, cfg, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.results, args.output)
