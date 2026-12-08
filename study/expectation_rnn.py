"""Train two matched time mappings on the original two-stage evidence task."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .io import load_config, rng_stream, write_json, write_rows
from .network import Adam, RateRNN
from .task import sample_pulses, trial
from .timing import shifted_input, targets


def usual_trials(first, probability, rng):
    selected = np.zeros(first.size, dtype=bool)
    for context in (0, 1):
        indices = np.flatnonzero(first == context)
        count = probability * len(indices)
        if not float(count).is_integer():
            raise ValueError("The cue counts must support the specified exact frequency.")
        selected[rng.permutation(indices)[:int(count)]] = True
    return selected


def variable_sequence(base, length, gaps):
    # Place each trial's suffix at its actual time. Padded steps carry zero loss.
    total = 2 * length + int(gaps.max())
    inputs = np.zeros((total, base.shape[1], base.shape[2]), dtype=base.dtype)
    inputs[:length] = base[:length]
    for gap in np.unique(gaps):
        selected = gaps == gap
        start = length + gap
        inputs[start:start + length, selected] = base[length:, selected]
    return inputs, (2 * length + gaps - 1)


def training_step(model, optimizer, base, gaps, first_target, final_target, cfg):
    length = cfg["pulses_per_phase"]
    inputs, ends = variable_sequence(base, length, gaps)
    prediction, states, activations = model.forward(inputs)
    indices = np.arange(len(gaps))
    first_error = prediction[length - 1] - first_target
    final_error = prediction[ends, indices] - final_target
    gradient = np.zeros_like(prediction)
    gradient[length - 1] = 2 * cfg["initial_loss_weight"] * first_error / len(gaps)
    gradient[ends, indices] = 2 * final_error / len(gaps)
    norm = optimizer.update(model.backward(inputs, states, activations, gradient))
    return float(np.mean(first_error ** 2)), float(np.mean(final_error ** 2)), float(norm)


def train_pair(cfg, seed):
    models = [RateRNN(5, cfg["hidden"], cfg["update_fraction"], rng_stream(seed, 60))
              for _ in range(2)]
    optimizers = [Adam(m.params, cfg["learning_rate"], cfg["clip_norm"]) for m in models]
    stimulus_rng, time_rng = rng_stream(seed, 61), rng_stream(seed, 62)
    logs = []
    counts = np.zeros((2, 2, 2), dtype=np.int64)
    for update in range(1, cfg["updates"] + 1):
        batch = cfg["batch_size"]
        pulses = sample_pulses(stimulus_rng, cfg["pulses_per_phase"], batch, balanced=True)
        second = stimulus_rng.integers(0, 2, batch)
        rule = stimulus_rng.integers(0, 2, batch)
        base, first, final, _ = trial(pulses, second, rule, 0, False)
        usual = usual_trials(pulses.first_context, cfg["usual_probability"], time_rng)
        for early_context, (model, optimizer) in enumerate(zip(models, optimizers)):
            short = (pulses.first_context == early_context) == usual
            gap_index = (~short).astype(np.int64)
            gaps = np.asarray(cfg["gaps"])[gap_index]
            np.add.at(counts[early_context], (pulses.first_context, gap_index), 1)
            loss1, loss2, norm = training_step(model, optimizer, base, gaps, first, final, cfg)
            if update == 1 or update % cfg["log_every"] == 0 or update == cfg["updates"]:
                logs.append(dict(update=update, early_context=early_context, first_mse=loss1,
                                 final_mse=loss2, gradient_norm=norm))
    return models, counts, logs


def evaluate(models, cfg, seed):
    length = cfg["pulses_per_phase"]
    pulses = sample_pulses(rng_stream(seed, 63), length, cfg["test_trials"], balanced=True)
    delta = cfg["perturb_sd"]
    variants = (pulses, shifted_input(pulses, delta), shifted_input(pulses, -delta))
    shape = (len(models), len(cfg["gaps"]), 2, pulses.size)
    outputs = np.empty(shape, np.float32)
    slopes = np.empty_like(outputs)
    for g, gap in enumerate(cfg["gaps"]):
        for rule in (0, 1):
            xs = [trial(p, 1 - p.first_context, rule, gap, False)[0] for p in variants]
            for mapping, model in enumerate(models):
                native, plus, minus = (model.forward(x)[0][-1] for x in xs)
                outputs[mapping, g, rule] = native
                slopes[mapping, g, rule] = (plus - minus) / (2 * delta)
    return dict(prediction=outputs, input_slope=slopes, prefix=pulses.prefix, suffix=pulses.suffix,
                first_context=pulses.first_context, switch_target=targets(pulses)[1])


def run(config, protocol, output):
    # Commit the whole directory only after every checkpoint and raw trial file exists.
    cfg = load_config(config)
    if len(cfg["gaps"]) != 2 or not 0 < cfg["gaps"][0] < cfg["gaps"][1]:
        raise ValueError("Two distinct, positive, ordered gaps are required.")
    out = output.resolve()
    if out.exists():
        raise FileExistsError(f"Choose a fresh output directory: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    timestamp = datetime.now(timezone.utc).isoformat()
    with TemporaryDirectory(dir=out.parent, prefix=".expectation-rnn-") as temp:
        dest = Path(temp) / "result"
        (dest / "runs").mkdir(parents=True)
        (dest / "config.json").write_bytes(config.read_bytes())
        (dest / "protocol.md").write_bytes(protocol.read_bytes())
        for seed in cfg["seeds"]:
            folder = dest / "runs" / str(seed)
            folder.mkdir()
            models, counts, logs = train_pair(cfg, seed)
            write_rows(folder / "training.csv", logs)
            np.save(folder / "training_counts.npy", counts, allow_pickle=False)
            params = {f"map{mapping}_{key}": value for mapping, model in enumerate(models)
                      for key, value in model.params.items()}
            np.savez_compressed(folder / "weights.npz", **params)
            np.savez_compressed(folder / "trials.npz", **evaluate(models, cfg, seed))
            print(f"Trained and evaluated both cue mappings for {seed} ({perf_counter()-start:.1f}s)",
                  flush=True)
        write_json(dest / "runtime.json", dict(started_utc=timestamp, seconds=perf_counter()-start,
                   numpy=np.__version__, config_sha256=hashlib.sha256(config.read_bytes()).hexdigest(),
                   protocol_sha256=hashlib.sha256(protocol.read_bytes()).hexdigest()))
        dest.rename(out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/behavior_bridge.json"))
    parser.add_argument("--plan", type=Path, default=Path("docs/behavior_protocol.md"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.plan, args.output)
