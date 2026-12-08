"""Compute condition-level metrics directly from retained trial arrays."""

from collections import defaultdict

import numpy as np

from .io import write_rows

MODELS = ("full", "gated", "oracle_full", "oracle_gated")
RULES = ("prospective", "retrospective")
AXES = ("old_relevant", "old_irrelevant")


def scores(prediction, target):
    return {
        "accuracy": float(np.mean((prediction >= 0) == (target >= 0))),
        "rmse": float(np.sqrt(np.mean((prediction - target) ** 2))),
    }


def summarize_seed(seed, values, gaps):
    performance, intervention, contrasts = [], [], []
    target, pred = values["target"], values["prediction"]
    slopes, shams = values["targeted_slope"], values["sham_slope"]
    n = target.shape[-1]
    for m, model in enumerate(MODELS[:2]):
        performance.append(dict(
            seed=seed, model=model, gap=-1, switch=-1, rule="initial", n=n,
            **scores(values["initial_prediction"][m], values["initial_target"])
        ))
    for g, gap in enumerate(gaps):
        for switch in range(2):
            for r, rule in enumerate(RULES):
                for m, model in enumerate(MODELS):
                    performance.append(dict(
                        seed=seed, model=model, gap=gap, switch=switch, rule=rule, n=n,
                        **scores(pred[m, g, switch, r], target[switch, r])
                    ))
                for a, axis in enumerate(AXES):
                    intervention.append(dict(
                        seed=seed, gap=gap, switch=switch, rule=rule, axis=axis, n=n,
                        slope=float(slopes[g, switch, r, a].mean()),
                        sham_abs_slope=float(np.abs(shams[g, switch, r, a]).mean())
                    ))
            difference = slopes[g, switch, 1] - slopes[g, switch, 0]
            sham_difference = shams[g, switch, 1, 1] - shams[g, switch, 0, 1]
            retro_target = target[switch, 1]
            gain = scores(pred[0, g, switch, 1], retro_target)["accuracy"]
            gain -= scores(pred[1, g, switch, 1], retro_target)["accuracy"]
            contrasts.append(dict(
                seed=seed, gap=gap, switch=switch, n=n,
                d_irrelevant=float(difference[1].mean()),
                d_relevant=float(difference[0].mean()),
                sham_abs_d_irrelevant=float(np.abs(sham_difference).mean()),
                accuracy_gain_pp=100 * gain,
            ))
    return performance, intervention, contrasts


def group_stats(rows, keys, metrics):
    groups = defaultdict(list)
    for row in rows:
        groups[tuple(row[k] for k in keys)].append(row)
    summaries = []
    for group, observations in groups.items():
        n = len(observations)
        record = dict(zip(keys, group))
        record.update(seeds=n, trials_per_seed=observations[0]["n"])
        for metric in metrics:
            values = np.array([row[metric] for row in observations])
            record.update({
                f"{metric}_mean": float(values.mean()),
                f"{metric}_sd": float(values.std(ddof=1)) if n > 1 else "",
                f"{metric}_min": float(values.min()),
                f"{metric}_max": float(values.max()),
            })
        summaries.append(record)
    return summaries


def write_summaries(out, performance, intervention, contrasts, decoders):
    write_rows(out / "performance_by_seed.csv", performance)
    write_rows(out / "intervention_by_seed.csv", intervention)
    write_rows(out / "contrasts_by_seed.csv", contrasts)
    write_rows(out / "decoders_by_seed.csv", decoders)
    write_rows(out / "performance_summary.csv", group_stats(
        performance, ("model", "gap", "switch", "rule"), ("accuracy", "rmse")
    ))
    write_rows(out / "intervention_summary.csv", group_stats(
        intervention, ("gap", "switch", "rule", "axis"), ("slope", "sham_abs_slope")
    ))
    write_rows(out / "contrasts_summary.csv", group_stats(
        contrasts, ("gap", "switch"),
        ("d_irrelevant", "d_relevant", "sham_abs_d_irrelevant", "accuracy_gain_pp")
    ))
