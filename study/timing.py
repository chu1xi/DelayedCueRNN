"""Test the selective use of previous evidence under different cue-delay schedules."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import platform
import time

import numpy as np

from .intervention import edit_directions, fit_decoders, paired_slope
from .io import load_config, rng_stream, write_json, write_rows
from .network import RateRNN
from .run import train
from .task import Pulses, sample_pulses, trial
from .timing_stats import summarize


def balanced_schedule(cfg, seed):
    gaps = cfg["variable_gaps"]
    if not gaps or np.mean(gaps) != cfg["training_gap"] or cfg["updates"] % len(gaps):
        raise ValueError("Both training schedules must have exactly the same mean duration.")
    if set(cfg["heldout_gaps"]) & {cfg["training_gap"], *gaps}:
        raise ValueError("A primary test gap also occurs in training.")
    if not set(cfg["heldout_gaps"]) <= set(cfg["test_gaps"]):
        raise ValueError("A primary gap is missing from the test set.")
    rng = rng_stream(seed, 5)
    return np.concatenate([rng.permutation(gaps) for _ in range(cfg["updates"] // len(gaps))])


def cue_states(model, pulses, gaps):
    length = len(pulses.prefix)
    inputs = trial(pulses, pulses.first_context, 0, max(gaps), False)[0]
    _, history, _ = model.forward(inputs[:length + max(gaps)])
    return history[length + np.asarray(gaps)]


def shifted_input(pulses, delta):
    """Shift only the standardized sum of the previously unselected channel."""
    prefix = pulses.prefix.copy()
    rows = np.arange(pulses.size)
    old_irrelevant = 1 - pulses.first_context
    prefix[:, rows, old_irrelevant] += delta / np.sqrt(len(prefix))
    return Pulses(prefix, pulses.suffix, pulses.first_context)


def targets(pulses):
    return np.stack([[trial(pulses, pulses.first_context ^ switch, rule, 0, False)[2]
                      for rule in (0, 1)] for switch in (0, 1)])


def evaluate(model, calibration, test, seed, cfg):
    length = len(test.prefix)
    gaps = cfg["test_gaps"]
    eps = cfg["perturb_sd"]
    first = test.first_context
    post = {(s, r): trial(test, first ^ s, r, 0, False)[0][length:]
            for s in (0, 1) for r in (0, 1)}
    cal_states = cue_states(model, calibration, gaps)
    native = cue_states(model, test, gaps)
    plus = cue_states(model, shifted_input(test, eps), gaps)
    minus = cue_states(model, shifted_input(test, -eps), gaps)
    shape = (len(gaps), 2, 2, test.size)
    prediction = np.empty(shape, dtype=np.float32)
    input_slope = np.empty_like(prediction)
    state_slope = np.empty((*shape[:3], 2, test.size), dtype=np.float32)
    decoded = np.empty((len(gaps), test.size, 2), dtype=np.float64)
    sham_d = np.empty((len(gaps), cfg["shams"], test.size), dtype=np.float32)
    for g, gap in enumerate(gaps):
        probes = fit_decoders(cal_states[g], calibration, cfg["ridge"])
        rng = np.random.default_rng(np.random.SeedSequence([seed, 6, gap]))
        directions, shams = edit_directions(probes, rng, cfg["shams"])
        for ctx, (mean, weights, intercept) in enumerate(probes):
            sel = first == ctx
            decoded[g, sel] = (native[g, sel] - mean) @ weights + intercept
        for (switch, rule), suffix in post.items():
            prediction[g, switch, rule] = model.forward(suffix, native[g])[0][-1]
            above = model.forward(suffix, plus[g])[0][-1]
            below = model.forward(suffix, minus[g])[0][-1]
            input_slope[g, switch, rule] = (above - below) / (2 * eps)
            for axis in (0, 1):
                state_slope[g, switch, rule, axis] = paired_slope(
                    model, suffix, native[g], directions[first, axis], eps)
        for j in range(cfg["shams"]):
            vector = shams[first, 1, j]
            s_pro = paired_slope(model, post[1, 0], native[g], vector, eps)
            s_retro = paired_slope(model, post[1, 1], native[g], vector, eps)
            sham_d[g, j] = s_retro - s_pro
    return dict(prediction=prediction, input_slope=input_slope, state_slope=state_slope,
                decoded=decoded, sham_d=sham_d)


def run(args):
    out = args.output
    start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    if args.mode == "frozen":
        cfg = load_config(args.results / "config.json")
        cfg["test_gaps"] = [1, 16]
        cfg["source"] = "frozen weights and test trials from experiment 1"
    else:
        cfg = load_config(args.config)
        balanced_schedule(cfg, cfg["seeds"][0])
    out.mkdir(parents=True, exist_ok=False)
    if args.mode == "frozen":
        write_json(out / "config.json", cfg)
    else:
        (out / "config.json").write_bytes(args.config.read_bytes())
    plan = args.plan.read_bytes()
    (out / "protocol.md").write_bytes(plan)
    write_json(out / "numpy-build.txt", np.show_config(mode="dicts"))
    for seed in cfg["seeds"]:
        run_dir = out / "runs" / str(seed)
        run_dir.mkdir(parents=True)
        length = cfg["pulses_per_phase"]
        cal = sample_pulses(rng_stream(seed, 3), length, cfg["calibration_trials"], balanced=True)
        if args.mode == "frozen":
            source = args.results / "runs" / str(seed)
            with np.load(source / "trials.npz", allow_pickle=False) as saved:
                test = Pulses(saved["prefix"], saved["suffix"], saved["first_context"])
            model = RateRNN(5, cfg["hidden"], cfg["update_fraction"], rng_stream(seed, 1))
            with np.load(source / "weights.npz", allow_pickle=False) as weights:
                for key, value in model.params.items():
                    value[:] = weights["full_" + key]
            raw = evaluate(model, cal, test, seed, cfg)
            np.savez_compressed(run_dir / "reference_trials.npz", **raw)
        else:
            test = sample_pulses(rng_stream(seed, 4), length, cfg["test_trials"], balanced=True)
            schedule = balanced_schedule(cfg, seed)
            np.save(run_dir / "variable_training_gaps.npy", schedule, allow_pickle=False)
            for regime, steps in (("fixed", None), ("variable", schedule)):
                model, log = train(seed, cfg, early_gate=False, gap_schedule=steps)
                write_rows(run_dir / f"train_{regime}.csv", log)
                np.savez_compressed(run_dir / f"{regime}_weights.npz", **model.params)
                raw = evaluate(model, cal, test, seed, cfg)
                np.savez_compressed(run_dir / f"{regime}_trials.npz", **raw)
        np.savez_compressed(run_dir / "test.npz", prefix=test.prefix, suffix=test.suffix,
                            first_context=test.first_context, target=targets(test))
        print(f"Finished seed {seed} ({time.perf_counter() - start:.1f} seconds elapsed)", flush=True)
    summarize(out, out)
    write_json(out / "runtime.json", dict(
        mode=args.mode, started_utc=started, seconds=time.perf_counter() - start,
        python=platform.python_version(), numpy=np.__version__, system=platform.platform(),
        machine=platform.machine(), plan_sha256=hashlib.sha256(plan).hexdigest(),
        config_sha256=hashlib.sha256((out / "config.json").read_bytes()).hexdigest(),
    ))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="mode", required=True)
    training = commands.add_parser("train", help="Train paired fixed- and variable-gap networks")
    training.add_argument("--config", required=True, type=Path)
    frozen = commands.add_parser("frozen", help="Evaluate the saved experiment 1 networks")
    frozen.add_argument("--results", required=True, type=Path)
    for command in (training, frozen):
        command.add_argument("--output", required=True, type=Path, help="Fresh run directory")
        command.add_argument("--plan", type=Path, default=Path("docs/timing_protocol.md"))
    run(parser.parse_args())
