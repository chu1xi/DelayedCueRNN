"""Replay selected new trials through the original network and verify the frozen checkpoints."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .io import load_config, rng_stream
from .network import RateRNN
from .task import Pulses, sample_pulses, trial


def load_checkpoint(path, checksum, training):
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Checkpoint digest differs: {path}")
    model = RateRNN(5, training["hidden"], training["update_fraction"], rng_stream(0, 1))
    with np.load(path, allow_pickle=False) as saved:
        for name in model.params:
            model.params[name][:] = saved[name]
    return model


def replay(model, pulses, gap, epsilon, offset=None):
    length = len(pulses.prefix)
    first = pulses.first_context
    native = []
    slopes = []
    for rule in (0, 1):
        base = trial(pulses, 1 - first, rule, gap, False)[0]
        outputs = []
        for delta in (0, epsilon, -epsilon):
            x = base.copy()
            x[:length, np.arange(pulses.size), 1 - first] += delta / np.sqrt(length)
            if offset is None:
                y = model.forward(x)[0][-1]
            else:
                # This route never computes the current test trial's reference-gap state.
                boundary = length + gap
                state = model.forward(x[:boundary])[1][-1]
                y = model.forward(x[boundary:], state + offset[first])[0][-1]
            outputs.append(y)
        native.append(outputs[0])
        slopes.append((outputs[1] - outputs[2]) / (2 * epsilon))
    return native, slopes


def compare(recomputed, predictions, slopes):
    for expected, archived in zip(recomputed, (predictions, slopes)):
        np.testing.assert_allclose(expected, archived, atol=5e-5, rtol=2e-5)


def verify(results, paired_run, specialists):
    cfg = load_config(results / "config.json")
    training = load_config(results / "training_config.json")
    layout = load_config(results / "layout.json")
    digests = load_config(results / "checkpoint_sha256.json")
    recorded = load_config(results / "runtime.json")
    for name, field in (("config.json", "config_sha256"), ("protocol.md", "plan_sha256"),
                        ("sensitivity.md", "sensitivity_sha256")):
        if hashlib.sha256((results / name).read_bytes()).hexdigest() != recorded[field]:
            raise ValueError(f"Recorded file digest differs: {name}")
    methods = layout["state_methods"]
    anchor_i = cfg["state_gaps"].index(cfg["anchor_gap"])
    gap = cfg["score_state_gaps"][0]
    g = cfg["state_gaps"].index(gap)
    epsilon = training["perturb_sd"]
    for seed in training["seeds"]:
        folder = results / "runs" / str(seed)
        gen = sample_pulses(rng_stream(seed, cfg["test_stream"]), training["pulses_per_phase"],
                            cfg["test_trials"], balanced=True)
        with np.load(folder / "stimuli.npz", allow_pickle=False) as saved:
            for name in ("prefix", "suffix", "first_context"):
                np.testing.assert_array_equal(saved[name], getattr(gen, name))
        n = min(16, gen.size)
        subset = Pulses(gen.prefix[:, :n], gen.suffix[:, :n], gen.first_context[:n])
        models = {}
        for key, checksum in digests[str(seed)].items():
            if key.startswith("specialist_"):
                trained = int(key.split("_")[1])
                path = specialists / "runs" / str(seed) / f"fixed_{trained}_weights.npz"
            else:
                path = paired_run / "runs" / str(seed) / f"{key}_weights.npz"
            models[key] = load_checkpoint(path, checksum, training)
        for regime in ("fixed", "variable"):
            with np.load(folder / f"state_{regime}.npz", allow_pickle=False) as raw:
                outputs, slopes = raw["prediction"], raw["input_slope"]
                for k in range(len(methods)):
                    np.testing.assert_array_equal(outputs[anchor_i, k], outputs[anchor_i, 0])
                    np.testing.assert_array_equal(slopes[anchor_i, k], slopes[anchor_i, 0])
                mean_offset = raw["means"][anchor_i] - raw["means"][g]
                for name, offset in (("native", None), ("mean", mean_offset)):
                    j = methods.index(name)
                    compare(replay(models[regime], subset, gap, epsilon, offset),
                            outputs[g, j, :, :n], slopes[g, j, :, :n])
        with np.load(folder / "midpoint.npz", allow_pickle=False) as raw:
            outputs, slopes = raw["prediction"], raw["input_slope"]
            for i, (lo, mid, hi) in enumerate(cfg["midpoint_triples"]):
                for key, model_name in (("lower", f"specialist_{lo}"), ("upper", f"specialist_{hi}"),
                                        ("variable", "variable")):
                    j = layout["midpoint_groups"].index(key)
                    compare(replay(models[model_name], subset, mid, epsilon),
                            outputs[i, j, :, :n], slopes[i, j, :, :n])
    print(f"Verified protocol and checkpoint digests, fresh stimuli, reference-gap identities "
          f"and native/shifted trial replays for {len(training['seeds'])} seeds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results/followup"))
    parser.add_argument("--paired-run", type=Path, default=Path("results/timing"))
    parser.add_argument("--specialists", type=Path, default=Path("results/specialists"))
    args = parser.parse_args()
    verify(args.results, args.paired_run, args.specialists)
