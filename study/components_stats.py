"""Rebuild the natural timing cost and matched-control comparison from physical cells."""
import argparse
from pathlib import Path

import numpy as np

from .components import ARMS, cue_basis
from .directions_stats import one_sided_sign
from .io import load_config, write_json, write_rows
from .match_rt_fit import balanced_cells
from .match_rt_score import interval


def timing_costs(physical_medians):
    balanced = balanced_cells(physical_medians[..., None])
    return (balanced[..., 0, 0] - balanced[..., 1, 0]).mean(axis=(-2, -1))


def geometry(archive, rank_tol):
    cal = archive["calibration_means"].astype(np.float64)
    test = archive["test_means"]
    outside_energy = total_energy = test_energy = remaining = 0.
    leaked = residual_energy = 0.
    ranks = []
    for m, projector in enumerate(archive["projectors"]):
        raw = cal[m, :, 1] - cal[m, :, 0]
        residual = raw.mean(axis=0) @ (np.eye(len(projector)) - projector)
        total_energy += (raw**2).sum()
        outside_energy += len(raw) * np.dot(residual, residual)
        test_delta = test[m, :, 1] - test[m, :, 0]
        held = test_delta - test_delta @ projector
        test_energy += (held**2).sum()
        remaining += ((held - residual)**2).sum()
        basis = cue_basis(test[m], rank_tol)
        leaked += np.sum((basis @ residual)**2)
        residual_energy += np.dot(residual, residual)
        ranks.append(int(round(np.trace(projector))))
    # A vanished denominator denotes an undefined length ratio, not evidence of no change.
    def relative(a, b):
        return float(np.sqrt(a / b)) if b > 1e-24 else None
    return dict(residual_energy_pct=100*outside_energy/total_energy if total_energy else None,
                held_remaining_pct=100*relative(remaining, test_energy) if test_energy > 1e-24 else None,
                held_cue_leak_pct=100*relative(leaked, residual_energy) if residual_energy > 1e-24 else None,
                min_rank=min(ranks), max_rank=max(ranks))


def examine(data, metrics, arm_names, joint_only, quantile):
    med = data[..., metrics.index("joint_edited_ms" if joint_only else "correct_median_ms")]
    costs = timing_costs(med)
    original = timing_costs(data[..., metrics.index("joint_native_ms")]) if joint_only else np.full_like(costs, costs[0])
    reduction = original - costs
    control = reduction[arm_names == "sham"]
    threshold = float(np.quantile(np.abs(control), quantile))
    row = dict(sham_q95=threshold, primary_ms=float(reduction[1] - threshold),
               span_minus_residual=float(reduction[2] - reduction[1]),
               interaction=float(reduction[3] - reduction[2] - reduction[1]))
    for arm, name in enumerate(ARMS):
        row[name + "_cost"] = float(costs[arm])
        row[name + "_drop"] = float(reduction[arm])
        row[name + "_accuracy_pct"] = 100*float(data[arm, ..., metrics.index("accuracy")].mean())
        row[name + "_joint_pct"] = 100*float(data[arm, ..., metrics.index("joint_fraction")].mean())
        row[name + "_outside_pct"] = 100*float(data[arm, ..., metrics.index("outside_fraction")].mean())
    return row, control


def summarize(source, output):
    manifest, config = (load_config(source/name) for name in ("manifest.json", "config.json"))
    all_rows, null_rows, geometry_rows = [], [], []
    results = {}
    for cohort, seeds in manifest["cohorts"].items():
        for seed in seeds:
            with np.load(source/"runs"/cohort/f"{seed}.npz", allow_pickle=False) as z:
                metrics, labels = z["metrics"].tolist(), z["arm_names"]
                if labels[:len(ARMS)].tolist() != list(ARMS) or sum(labels == "sham") != manifest["sham_directions"]:
                    raise ValueError("Unexpected intervention set.")
                physical = z["by_cell"]
                geo = geometry(z, config["rank_rtol"])
                geometry_rows.append(dict(cohort=cohort, seed=seed, **geo))
                for mode, policy, joint in (("correct", 0, False), ("clipped", 1, False),
                                           ("joint", 0, True)):
                    row, sham = examine(physical[policy], metrics, labels, joint, config["quantile"])
                    all_rows.append(dict(cohort=cohort, seed=seed, mode=mode, **row))
                    null_rows.extend(dict(cohort=cohort, seed=seed, mode=mode, draw=i,
                                          attenuation_ms=float(v)) for i, v in enumerate(sham))
        def summarize_rows(rows, skip):
            stats = {}
            for key in rows[0]:
                if key in skip:
                    continue
                vals = [r[key] for r in rows if r[key] is not None]
                stats[key] = (interval(vals, seed=config["bootstrap_seed"], draws=config["bootstrap_draws"])
                              if vals else dict(n=0, mean=None, sd=None, positive=0, ci95=None))
            return stats
        group = {}
        for mode in ("correct", "clipped", "joint"):
            rows = [r for r in all_rows if r["cohort"] == cohort and r["mode"] == mode]
            stats = summarize_rows(rows, ("cohort", "seed", "mode"))
            primary = stats["primary_ms"]
            primary["p_sign"] = one_sided_sign([r["primary_ms"] for r in rows])
            primary["passes"] = (primary["ci95"][0] > 0 and primary["p_sign"] <= .05
                                 if primary["ci95"] is not None else None)
            group[mode] = stats
        group["geometry"] = summarize_rows([r for r in geometry_rows if r["cohort"] == cohort], ("cohort", "seed"))
        results[cohort] = group
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output/"by_seed.csv", all_rows)
    write_rows(output/"by_sham.csv", null_rows)
    write_rows(output/"geometry_by_seed.csv", geometry_rows)
    write_json(output/"summary.json", dict(cohorts=manifest["cohorts"], trials_per_cell=manifest["trials_per_cell"],
               sham_directions=manifest["sham_directions"], results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Choose a new output directory: {args.output}")
    summarize(args.source, args.output)
