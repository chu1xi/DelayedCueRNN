"""Aggregate fixed direction controls, keeping training seeds as the independent units."""

import argparse
from math import comb
from pathlib import Path

import numpy as np

from .io import load_config, write_json, write_rows
from .match_rt_score import interval


def one_sided_sign(values):
    nonzero = [v for v in values if abs(v) > 1e-10]
    n = len(nonzero)
    successes = sum(v > 0 for v in nonzero)
    return sum(comb(n, j) for j in range(successes, n + 1)) / 2**n if n else 1.


def direction_strengths(metric, labels, quantile):
    # metric is [direction, mapping, cue, match]. A random direction chooses one sign per
    # mapping and cue, after averaging the two match conditions measured on that same axis.
    local = metric.mean(axis=-1)
    signed = local.mean(axis=(1, 2))
    favorable = np.abs(local).mean(axis=(1, 2))
    indices = {kind: np.flatnonzero(labels == kind) for kind in np.unique(labels)}
    timing = signed[indices["timing"][0]]
    scores = {"timing": timing, "content": favorable[indices["content"][0]]}
    for kind in ("orthogonal", "readout"):
        values = favorable[indices[kind]]
        scores[kind + "_median"] = np.median(values)
        scores[kind + "_q95"] = np.quantile(values, quantile)
        scores[kind + "_exceed_fraction"] = np.mean(values >= timing)
    for kind in ("neutral_matched", "neutral_natural"):
        scores[kind] = signed[indices[kind][0]]
    scores["random_reference"] = max(scores["orthogonal_q95"], scores["readout_q95"])
    for name in ("random_reference", "content", "neutral_matched", "neutral_natural"):
        scores["over_" + name] = timing - scores[name]
    return scores, signed, favorable


def summarize(source, output):
    manifest, cfg = (load_config(source / name) for name in ("manifest.json", "config.json"))
    seed_rows, axes_rows = [], []
    for seed in manifest["seeds"]:
        with np.load(source / "runs" / f"{seed}.npz", allow_pickle=False) as archive:
            labels, metrics = archive["axis_labels"], archive["metrics"].tolist()
            if any(np.count_nonzero(labels == k) != manifest["axes"] for k in ("orthogonal", "readout")):
                raise ValueError("Direction sample does not match the protocol.")
            for policy, data in zip(archive["policies"].tolist(), archive["by_cell"]):
                for population, field in (("joint", "signed_ms"), ("all", "all_ms")):
                    scores, signed, favorable = direction_strengths(data[..., metrics.index(field)],
                                                                    labels, cfg["null_quantile"])
                    row = dict(seed=seed, policy=policy, population=population, **scores)
                    for kind in ("timing", "content", "orthogonal", "readout", "neutral_matched", "neutral_natural"):
                        selected = data[labels == kind]
                        for col in ("joint_correct", "native_accuracy", "toward_accuracy", "away_accuracy",
                                    "toward_faster_ms", "away_faster_ms", "outside_plus", "outside_minus",
                                    "norm_kept_plus", "norm_kept_minus"):
                            row[kind + "_" + col] = float(selected[..., metrics.index(col)].mean())
                    seed_rows.append(row)
                    axes_rows.extend(dict(seed=seed, policy=policy, population=population, index=i,
                                          kind=str(kind), signed_ms=signed[i], favored_ms=favorable[i])
                                     for i, kind in enumerate(labels))
    summary = {}
    for policy in ("exact", "clipped"):
        for population in ("joint", "all"):
            rows = [r for r in seed_rows if r["policy"] == policy and r["population"] == population]
            stats = {}
            for col in rows[0]:
                if col in ("seed", "policy", "population"):
                    continue
                values = [r[col] for r in rows]
                stats[col] = interval(values, seed=cfg["bootstrap_seed"], draws=cfg["bootstrap_draws"])
                if col == "over_random_reference":
                    stats[col]["p_one_sided_sign"] = one_sided_sign(values)
            summary[policy + "_" + population] = stats
    primary = summary["exact_joint"]["over_random_reference"]
    supported = (primary["ci95"][0] > 0 and primary["p_one_sided_sign"] <= .05
                 if primary["ci95"] is not None else None)
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "by_seed.csv", seed_rows)
    write_rows(output / "by_direction.csv", axes_rows)
    write_json(output / "summary.json", dict(seeds=manifest["seeds"], axes=manifest["axes"],
               trials_per_cell=manifest["trials_per_cell"], primary_supported=supported, results=summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    summarize(args.source, args.output)
