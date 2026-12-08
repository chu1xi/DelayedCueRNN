"""Calculate the distance-matched and state intervention contrasts from trial outputs."""

import argparse
from pathlib import Path

import numpy as np

from .io import load_config, write_json, write_rows
from .timing_stats import IDEAL, paired_uncertainty

METHODS = ("native", "mean", "deviation", "anchor", "reverse", "clipped", "reverse_clipped")
MIDPOINT_GROUPS = ("lower", "upper", "variable")
METRICS = ("input_d", "error", "pro_acc", "retro_acc")


def scores(pred, slope, target):
    d = float(slope[1].astype(np.float64).mean() - slope[0].astype(np.float64).mean())
    acc = ((pred >= 0) == (target >= 0)).mean(axis=1)
    return dict(input_d=d, error=abs(d - IDEAL), pro_acc=float(acc[0]), retro_acc=float(acc[1]))


def average(rows, keys):
    return {key: float(np.mean([r[key] for r in rows])) for key in keys}


def contrast(values, unit):
    stats = paired_uncertainty(values)
    return dict(mean=stats["mean_reduction"], sd=stats["sd_reduction"], n=stats["n"],
                positive=stats["positive"], percentile95=stats["percentile95"], unit=unit,
                bootstrap_seed=stats["bootstrap_seed"], bootstrap_resamples=stats["bootstrap_resamples"])


def seed_metrics(midpoint, states):
    groups = {group: average([r for r in midpoint if r["group"] == group], METRICS)
              for group in MIDPOINT_GROUPS}
    groups["specialists"] = average([groups["lower"], groups["upper"]], METRICS)
    result = dict(midpoint_error=groups["specialists"]["error"] - groups["variable"]["error"],
                  midpoint_retro_pp=100*(groups["variable"]["retro_acc"] - groups["specialists"]["retro_acc"]))
    summaries = {}
    for regime in ("fixed", "variable"):
        summaries[regime] = {}
        for method in METHODS:
            rows = [r for r in states if r["regime"] == regime and r["method"] == method]
            summaries[regime][method] = average(rows, (*METRICS, "outside_fraction"))
    f = summaries["fixed"]
    for method in METHODS[1:]:
        result[f"state_{method}_pp"] = 100*(f[method]["retro_acc"] - f["native"]["retro_acc"])
    result["state_mean_error"] = f["native"]["error"] - f["mean"]["error"]
    result["state_interaction_pp"] = (result["state_anchor_pp"] - result["state_mean_pp"]
                                      - result["state_deviation_pp"])
    return result, groups, summaries


def summarize(results, output):
    cfg = load_config(results / "config.json")
    training = load_config(results / "training_config.json")
    layout = load_config(results / "layout.json")
    if tuple(layout["state_methods"]) != METHODS or tuple(layout["midpoint_groups"]) != MIDPOINT_GROUPS:
        raise ValueError("Raw array labels do not match this analysis.")
    mids, state_rows, pairs, mid_by_seed, state_by_seed = [], [], [], [], []
    for seed in training["seeds"]:
        folder = results / "runs" / str(seed)
        with np.load(folder / "stimuli.npz", allow_pickle=False) as saved:
            target = saved["switch_target"]
        current_mid, current_states = [], []
        with np.load(folder / "midpoint.npz", allow_pickle=False) as raw:
            p, s = raw["prediction"], raw["input_slope"]
            for i, (a,m,b) in enumerate(cfg["midpoint_triples"]):
                for j, group in enumerate(MIDPOINT_GROUPS):
                    current_mid.append(dict(seed=seed, gap=m, left=a, right=b, distance=m-a,
                                            group=group, **scores(p[i,j], s[i,j], target)))
        for regime in ("fixed", "variable"):
            with np.load(folder / f"state_{regime}.npz", allow_pickle=False) as raw:
                p, s, outside = raw["prediction"], raw["input_slope"], raw["outside_fraction"]
                for i, gap in enumerate(cfg["state_gaps"]):
                    for j, method in enumerate(METHODS):
                        current_states.append(dict(seed=seed, regime=regime, gap=gap, method=method,
                                              **scores(p[i,j], s[i,j], target),
                                              outside_fraction=float(outside[i,j])))
        scored = [r for r in current_states if r["gap"] in cfg["score_state_gaps"]]
        comparisons, groups, states = seed_metrics(current_mid, scored)
        pairs.append(dict(seed=seed, **comparisons))
        mid_by_seed.extend(dict(seed=seed, group=k, **v) for k,v in groups.items())
        for regime, methods in states.items():
            state_by_seed.extend(dict(seed=seed, regime=regime, method=k, **v) for k,v in methods.items())
        mids.extend(current_mid)
        state_rows.extend(current_states)
    output.mkdir(parents=True, exist_ok=True)
    for name, rows in (("midpoint_by_seed_gap", mids), ("state_by_seed_gap", state_rows),
                       ("paired_by_seed", pairs), ("midpoint_by_seed", mid_by_seed),
                       ("state_by_seed", state_by_seed)):
        write_rows(output / f"{name}.csv", rows)
    contrasts = {key: contrast([r[key] for r in pairs], "percentage points" if key.endswith("pp")
                               else "output per input SD") for key in pairs[0] if key != "seed"}
    midpoint = {k: average([r for r in mid_by_seed if r["group"] == k], METRICS)
                for k in (*MIDPOINT_GROUPS,"specialists")}
    states = {regime: {m: average([r for r in state_by_seed if r["regime"] == regime and r["method"] == m],
                                  (*METRICS, "outside_fraction")) for m in METHODS}
              for regime in ("fixed", "variable")}
    write_json(output / "summary.json", dict(contrasts=contrasts, midpoint=midpoint, state=states))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    summarize(args.results, args.output)
