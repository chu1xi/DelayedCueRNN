"""Train adjacent-delay specialists and compare them on the same primary test trials."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import time

import numpy as np

from .io import indexed, load_config, rng_stream, write_json, write_rows
from .run import train
from .task import Pulses, sample_pulses
from .timing import evaluate
from .timing_stats import IDEAL, paired_uncertainty, scores_by_gap


def adjacent_pairs(cfg):
    pairs = []
    candidates = np.asarray(cfg["variable_gaps"])
    for gap in cfg["heldout_gaps"]:
        nearest = candidates[np.abs(candidates - gap) == np.abs(candidates - gap).min()]
        if len(nearest) != 1 or abs(nearest[0] - gap) != 1:
            raise ValueError(f"Test gap {gap} requires a unique adjacent training gap.")
        pairs.append((int(nearest[0]), gap))
    if len(set(x for x, _ in pairs)) != len(pairs):
        raise ValueError("Design requires a distinct specialist for each test gap.")
    return pairs


def analyze(reference, out, report_dir):
    cfg = load_config(reference / "config.json")
    main = indexed(reference / "by_seed_gap.csv", ("seed", "regime", "gap"))
    rows, pairs = [], []
    for seed in cfg["seeds"]:
        with np.load(reference / "runs" / str(seed) / "test.npz", allow_pickle=False) as data:
            pulses = Pulses(data["prefix"], data["suffix"], data["first_context"])
            target = data["target"]
        local = []
        for trained, gap in adjacent_pairs(cfg):
            folder = out / "runs" / str(seed)
            with np.load(folder / f"fixed_{trained}_trials.npz", allow_pickle=False) as raw:
                row = scores_by_gap(seed, "specialist", pulses, target, raw, [gap])[0]
            local.append(row)
            row["trained_gap"] = trained
            rows.append(row)
        spec_e = float(np.mean([abs(r["input_d"] - IDEAL) for r in local]))
        var_e = float(np.mean([abs(float(main[str(seed), "variable", str(r["gap"])]["input_d"])
                                   - IDEAL) for r in local]))
        pairs.append(dict(seed=seed, specialist_error=spec_e, variable_error=var_e,
                          paired_reduction=spec_e - var_e,
                          specialist_retro_acc=float(np.mean([r["retro_acc"] for r in local]))))
    report_dir.mkdir(parents=True, exist_ok=True)
    write_rows(report_dir / "by_seed_gap.csv", rows)
    write_rows(report_dir / "paired_by_seed.csv", pairs)
    desc = paired_uncertainty([row["paired_reduction"] for row in pairs])
    write_json(report_dir / "contrast.json", desc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-run", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for training")
    parser.add_argument("--plan", type=Path, default=Path("docs/specialists_protocol.md"))
    parser.add_argument("--reanalyze-to", type=Path, help="Only reanalyze saved trials")
    args = parser.parse_args()
    paired, out = args.paired_run, args.output
    if args.reanalyze_to:
        analyze(paired, out, args.reanalyze_to)
        return
    cfg = load_config(paired / "config.json")
    pairing = adjacent_pairs(cfg)
    started = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_bytes((paired / "config.json").read_bytes())
    plan = args.plan.read_bytes()
    (out / "protocol.md").write_bytes(plan)
    for seed in cfg["seeds"]:
        folder = out / "runs" / str(seed)
        folder.mkdir(parents=True)
        cal = sample_pulses(rng_stream(seed, 3), cfg["pulses_per_phase"],
                            cfg["calibration_trials"], balanced=True)
        with np.load(paired / "runs" / str(seed) / "test.npz", allow_pickle=False) as saved:
            test = Pulses(saved["prefix"], saved["suffix"], saved["first_context"])
        for trained, gap in pairing:
            one = dict(cfg, training_gap=trained, test_gaps=[gap])
            model, log = train(seed, one, early_gate=False)
            write_rows(folder / f"train_{trained}.csv", log)
            np.savez_compressed(folder / f"fixed_{trained}_weights.npz", **model.params)
            raw = evaluate(model, cal, test, seed, one)
            np.savez_compressed(folder / f"fixed_{trained}_trials.npz", **raw)
        print(f"Finished four specialists for seed {seed} ({time.perf_counter()-start:.1f}s)",
              flush=True)
    analyze(paired, out, out)
    write_json(out / "runtime.json", dict(
        started_utc=started, seconds=time.perf_counter()-start, pairs=pairing,
        config_sha256=hashlib.sha256((out / "config.json").read_bytes()).hexdigest(),
        plan_sha256=hashlib.sha256(plan).hexdigest()))


if __name__ == "__main__":
    main()
