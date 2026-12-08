"""Replay the same switch trials while perturbing each evidence sum separately."""
from pathlib import Path

import numpy as np

from .followup import frozen_model
from .io import load_config, write_json, write_rows
from .task import Pulses, trial
from .timing_stats import paired_uncertainty


CHANNELS = ("first", "other", "late")
RULES = ("prospective", "retrospective")


def replay_seed(folder, seed, cfg, gaps):
    with np.load(folder / "test.npz", allow_pickle=False) as saved:
        pulses = Pulses(saved["prefix"], saved["suffix"], saved["first_context"])
    n_steps = len(pulses.prefix)
    first = pulses.first_context
    switched = 1 - first
    rows = np.arange(pulses.size)
    epsilon = float(cfg["perturb_sd"])
    if epsilon <= 0 or len(pulses.suffix) != n_steps:
        raise ValueError("Expected equal-length phases and a positive pulse shift.")
    unit = epsilon / np.sqrt(n_steps)
    rows_out = []
    max_native, max_old = 0.0, 0.0
    for regime in ("fixed", "variable"):
        model = frozen_model(folder / f"{regime}_weights.npz", cfg, seed)
        with np.load(folder / f"{regime}_trials.npz", allow_pickle=False) as raw:
            prediction = raw["prediction"]
            old_slope = raw["input_slope"]
        for gap in gaps:
            g = cfg["test_gaps"].index(gap)
            for rule, name in enumerate(RULES):
                inputs = trial(pulses, switched, rule, gap, False)[0]
                native = model.forward(inputs)[0][-1]
                np.testing.assert_allclose(native, prediction[g, 1, rule], rtol=1e-5, atol=1e-5)
                max_native = max(max_native, float(np.max(np.abs(native - prediction[g, 1, rule]))))
                row = dict(seed=seed, regime=regime, gap=gap, rule=name, n=pulses.size)
                edits = ((slice(0, n_steps), first), (slice(0, n_steps), switched),
                         (slice(-n_steps, None), switched))
                for channel, (phase, physical) in zip(CHANNELS, edits):
                    plus, minus = inputs.copy(), inputs.copy()
                    plus[phase, rows, physical] += unit
                    minus[phase, rows, physical] -= unit
                    slope = (model.forward(plus)[0][-1] - model.forward(minus)[0][-1]) / (2 * epsilon)
                    if channel == "other":
                        np.testing.assert_allclose(slope, old_slope[g, 1, rule], rtol=1e-5, atol=1e-5)
                        max_old = max(max_old, float(np.max(np.abs(slope - old_slope[g, 1, rule]))))
                    row[channel] = float(slope.mean(dtype=np.float64))
                rows_out.append(row)
    return rows_out, max_native, max_old


def mean_interval(sample):
    stat = paired_uncertainty(sample)
    return dict(mean=stat["mean_reduction"], ci95=stat["percentile95"], n=stat["n"])


def write_paired_slopes(timing, output):
    """Keep exact stimulus magnitude and equal weight for each gap, then each seed."""
    timing, output = Path(timing), Path(output)
    cfg = load_config(timing / "config.json")
    gaps = sorted(set(cfg["heldout_gaps"]) | {cfg["training_gap"]})
    rows, max_native, max_old = [], 0.0, 0.0
    for seed in cfg["seeds"]:
        sample, native_error, slope_error = replay_seed(timing / "runs" / str(seed), seed, cfg, gaps)
        rows.extend(sample)
        max_native = max(max_native, native_error)
        max_old = max(max_old, slope_error)
    indexed = {(r["seed"], r["regime"], r["gap"], r["rule"]): r for r in rows}
    pools = dict(heldout=cfg["heldout_gaps"], anchor=[cfg["training_gap"]])
    summary = dict(epsilon=cfg["perturb_sd"], heldout_gaps=cfg["heldout_gaps"], seeds=cfg["seeds"],
                   max_native_replay_error=max_native, max_archived_other_slope_error=max_old, effects={})
    for regime in ("fixed", "variable"):
        summary["effects"][regime] = {}
        for block, scored in pools.items():
            result = {}
            for rule in RULES:
                result[rule] = {}
                for channel in CHANNELS:
                    by_seed = [np.mean([indexed[seed, regime, gap, rule][channel] for gap in scored])
                               for seed in cfg["seeds"]]
                    result[rule][channel] = mean_interval(by_seed)
            summary["effects"][regime][block] = result
    write_rows(output / "perturbation_by_seed_gap.csv", rows)
    write_json(output / "perturbation_summary.json", summary)
