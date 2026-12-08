"""Check paired exposure, masked training gradients, and archived decisions and input edits."""

import argparse
import hashlib
from pathlib import Path

import numpy as np

from .expectation_rnn import training_step
from .io import load_config
from .network import RateRNN
from .task import Pulses, sample_pulses, trial


def check_mixed_gradient(cfg):
    """Compare the training step to two ordinary, unpadded forward/backward passes."""
    class GradientCapture:
        def update(self, gradients):
            self.gradients = gradients
            return 0.0

    rng = np.random.default_rng(51)
    length = cfg["pulses_per_phase"]
    pulses = sample_pulses(rng, length, 20, balanced=True)
    c2, rule = rng.integers(0, 2, (2, pulses.size))
    base, y1, y2, _ = trial(pulses, c2, rule, 0, False)
    gaps = np.asarray(cfg["gaps"])[rng.permutation(pulses.size) % 2]
    model = RateRNN(5, cfg["hidden"], cfg["update_fraction"], rng)
    capture = GradientCapture()
    training_step(model, capture, base, gaps, y1, y2, cfg)
    expected = {k: np.zeros_like(v) for k, v in model.params.items()}
    for gap in cfg["gaps"]:
        mask = gaps == gap
        group = Pulses(pulses.prefix[:, mask], pulses.suffix[:, mask], pulses.first_context[mask])
        x, first_target, final_target, _ = trial(group, c2[mask], rule[mask], gap, False)
        y, states, activations = model.forward(x)
        dy = np.zeros_like(y)
        dy[length - 1] = 2 * cfg["initial_loss_weight"] * (y[length - 1] - first_target) / pulses.size
        dy[-1] = 2 * (y[-1] - final_target) / pulses.size
        for key, grad in model.backward(x, states, activations, dy).items():
            expected[key] += grad
    for key, grad in capture.gradients.items():
        np.testing.assert_allclose(grad, expected[key], atol=2e-6, rtol=1e-5)


def direct_prediction(prefix, suffix, first, gap, rule, delta, weights, rate):
    length, size, _ = prefix.shape
    x = np.zeros((2 * length + gap, size, 5), dtype=np.float32)
    x[:length, :, :2] = prefix
    x[:length, np.arange(size), 1 - first] += delta / np.sqrt(length, dtype=np.float32)
    x[:length, :, 2] = 2 * first - 1
    x[-length:, :, :2] = suffix
    x[-length:, :, 3] = 1 - 2 * first
    x[-length:, :, 4] = 2 * rule - 1
    state = np.zeros((size, len(weights["readout"])), dtype=np.float32)
    for pulse in x:
        drive = pulse @ weights["input"] + weights["bias"] + state @ weights["recurrent"]
        state = (1 - rate) * state + rate * np.tanh(drive)
    return state @ weights["readout"] + weights["intercept"]


def check_seed(folder, cfg):
    counts = np.load(folder / "training_counts.npy", allow_pickle=False)
    per_cue = cfg["updates"] * cfg["batch_size"] // 2
    usual_total = int(round(per_cue * cfg["usual_probability"]))
    with np.load(folder / "trials.npz", allow_pickle=False) as raw, \
            np.load(folder / "weights.npz", allow_pickle=False) as saved:
        c1 = raw["first_context"]
        assert np.array_equal(np.bincount(c1), [cfg["test_trials"] // 2] * 2)
        selected = np.concatenate([np.flatnonzero(c1 == channel)[:8] for channel in (0, 1)])
        first = c1[selected]
        prefix, suffix = raw["prefix"][:, selected], raw["suffix"][:, selected]
        pulses = cfg["pulses_per_phase"]
        scale = np.sqrt(pulses, dtype=np.float32)
        a, b = prefix.sum(axis=0) / scale, suffix.sum(axis=0) / scale
        rows = np.arange(first.size)
        expected = np.stack([(a[rows, cue] + b[rows, 1-first]) / np.sqrt(2, dtype=np.float32)
                             for cue in (first, 1-first)])
        np.testing.assert_allclose(raw["switch_target"][:, selected], expected, atol=2e-6)
        prediction, slope = raw["prediction"], raw["input_slope"]
        for mapping in (0, 1):
            weights = {k: saved[f"map{mapping}_{k}"]
                       for k in ("input", "recurrent", "bias", "readout", "intercept")}
            for g, gap in enumerate(cfg["gaps"]):
                for cue in (0, 1):
                    usual = (cue == mapping) == (g == 0)
                    assert counts[mapping, cue, g] == (usual_total if usual else per_cue - usual_total)
                for rule in (0, 1):
                    delta = cfg["perturb_sd"]
                    base, plus, minus = [
                        direct_prediction(prefix, suffix, first, gap, rule, shift, weights, cfg["update_fraction"])
                        for shift in (0, delta, -delta)]
                    np.testing.assert_allclose(prediction[mapping, g, rule, selected], base, atol=2e-5, rtol=1e-5)
                    np.testing.assert_allclose(slope[mapping, g, rule, selected], (plus - minus) / (2 * delta),
                                               atol=2e-5, rtol=1e-5)


def verify(root):
    cfg = load_config(root / "config.json")
    runtime = load_config(root / "runtime.json")
    for file, key in (("config.json", "config_sha256"), ("protocol.md", "protocol_sha256")):
        if hashlib.sha256((root / file).read_bytes()).hexdigest() != runtime[key]:
            raise ValueError(f"Archived {file} checksum differs from the training record.")
    check_mixed_gradient(cfg)
    for seed in cfg["seeds"]:
        check_seed(root / "runs" / str(seed), cfg)
    print(f"Verified gradients, exposure counts, targets, paired predictions and slopes for {len(cfg['seeds'])} seeds.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("results/expectation_rnn"))
    verify(parser.parse_args().model)
