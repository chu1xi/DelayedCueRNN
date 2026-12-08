"""Train, evaluate, and save entire context-task runs on a CPU."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import platform
import time

import numpy as np

from .intervention import calibrate, decode_test, paired_slope
from .io import load_config, rng_stream, write_json, write_rows
from .metrics import AXES, summarize_seed, write_summaries
from .network import Adam, RateRNN
from .task import sample_pulses, trial


def train(seed, cfg, early_gate, gap_schedule=None):
    start = time.perf_counter()
    model = RateRNN(5, cfg["hidden"], cfg["update_fraction"], rng_stream(seed, 1))
    opt = Adam(model.params, cfg["learning_rate"], cfg["clip_norm"])
    rng = rng_stream(seed, 2)
    length, batch = cfg["pulses_per_phase"], cfg["batch_size"]
    log = []
    for step in range(1, cfg["updates"] + 1):
        pulses = sample_pulses(rng, length, batch)
        second = rng.integers(0, 2, batch)
        retro = rng.integers(0, 2, batch)
        gap = cfg["training_gap"] if gap_schedule is None else int(gap_schedule[step - 1])
        inputs, initial, final, _ = trial(pulses, second, retro, gap, early_gate)
        prediction, states, activations = model.forward(inputs)
        first_error, final_error = prediction[length - 1] - initial, prediction[-1] - final
        gradient = np.zeros_like(prediction)
        gradient[length - 1] = (2 * cfg["initial_loss_weight"] / batch) * first_error
        gradient[-1] = (2 / batch) * final_error
        norm = opt.update(model.backward(inputs, states, activations, gradient))
        if step == 1 or step % cfg["log_every"] == 0 or step == cfg["updates"]:
            log.append(dict(
                update=step, initial_mse=float(np.mean(first_error**2)),
                final_mse=float(np.mean(final_error**2)), gradient_norm=float(norm),
                seconds=time.perf_counter() - start,
            ))
    return model, log


def evaluate(full, gated, seed, cfg):
    length, count = cfg["pulses_per_phase"], cfg["test_trials"]
    gaps = cfg["test_gaps"]
    pulses = sample_pulses(rng_stream(seed, 4), length, count, balanced=True)
    first = pulses.first_context
    full_prefix = trial(pulses, first, 0, 0, early_gate=False)[0][:length]
    gate_prefix = trial(pulses, first, 0, 0, early_gate=True)[0][:length]
    full_initial, full_states, _ = full.forward(full_prefix)
    gate_initial = gated.forward(gate_prefix)[0]
    h = full_states[-1]
    vectors, sham_vectors, decoders = calibrate(
        full, rng_stream(seed, 3), length, cfg["calibration_trials"], cfg["ridge"], cfg["shams"]
    )
    decoder_r2 = decode_test(h, pulses, decoders)
    initial_slopes = vectors @ full.params["readout"]
    decoder_rows = []
    for context in range(2):
        state_norm = float(np.mean(np.linalg.norm(h[first == context], axis=1)))
        for a, axis in enumerate(AXES):
            norm = float(np.linalg.norm(vectors[context, a]))
            decoder_rows.append(dict(
                seed=seed, first_context=context, axis=axis, n=count // 2,
                heldout_r2=float(decoder_r2[context, a]), direction_norm=norm,
                mean_state_norm=state_norm, perturb_norm_ratio=cfg["perturb_sd"] * norm / state_norm,
                initial_readout_slope=float(initial_slopes[context, a]),
            ))
    values = dict(
        prefix=pulses.prefix, suffix=pulses.suffix, first_context=first,
        initial_prediction=np.stack([full_initial[-1], gate_initial[-1]]),
        initial_target=pulses.prefix_sums()[np.arange(count), first],
        target=np.empty((2, 2, count), dtype=np.float32),
        prediction=np.empty((4, len(gaps), 2, 2, count), dtype=np.float32),
        targeted_slope=np.empty((len(gaps), 2, 2, 2, count), dtype=np.float32),
        sham_slope=np.empty((len(gaps), 2, 2, 2, cfg["shams"], count), dtype=np.float32),
        probe_weights=np.stack([d[1] for d in decoders]),
        probe_state_means=np.stack([d[0] for d in decoders]),
        probe_intercepts=np.stack([d[2] for d in decoders]),
        edit_vectors=vectors, sham_vectors=sham_vectors,
        initial_targeted_slope=initial_slopes,
    )
    for g, gap in enumerate(gaps):
        for switch in range(2):
            second = first ^ switch
            for r in range(2):
                x, _, target, oracle = trial(pulses, second, r, gap, early_gate=False)
                x_gate, _, _, oracle_gate = trial(pulses, second, r, gap, early_gate=True)
                values["target"][switch, r] = target
                values["prediction"][:, g, switch, r] = np.stack([
                    full.forward(x)[0][-1], gated.forward(x_gate)[0][-1], oracle, oracle_gate
                ])
                for a in range(2):
                    values["targeted_slope"][g, switch, r, a] = paired_slope(
                        full, x[length:], h, vectors[first, a], cfg["perturb_sd"]
                    )
                    for j in range(cfg["shams"]):
                        values["sham_slope"][g, switch, r, a, j] = paired_slope(
                            full, x[length:], h, sham_vectors[first, a, j], cfg["perturb_sd"]
                        )
    return values, decoder_rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="A new run directory")
    parser.add_argument("--plan", type=Path, help="Save a copy and SHA-256 of the pre-run protocol")
    args = parser.parse_args()
    cfg = load_config(args.config)
    plan = args.plan.read_bytes() if args.plan else None
    out = args.output
    start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_bytes(args.config.read_bytes())
    if plan is not None:
        (out / "protocol.md").write_bytes(plan)
    performance, interventions, contrasts, decoders = [], [], [], []
    durations = []
    for seed in cfg["seeds"]:
        seed_start = time.perf_counter()
        seed_dir = out / "runs" / str(seed)
        seed_dir.mkdir(parents=True)
        full, full_log = train(seed, cfg, early_gate=False)
        gated, gate_log = train(seed, cfg, early_gate=True)
        write_rows(seed_dir / "train_full.csv", full_log)
        write_rows(seed_dir / "train_gated.csv", gate_log)
        np.savez_compressed(seed_dir / "weights.npz", **{
            f"{label}_{name}": array
            for label, model in (("full", full), ("gated", gated))
            for name, array in model.params.items()
        })
        values, rows = evaluate(full, gated, seed, cfg)
        np.savez_compressed(seed_dir / "trials.npz", **values)
        acc, slopes, effects = summarize_seed(seed, values, cfg["test_gaps"])
        performance.extend(acc)
        interventions.extend(slopes)
        contrasts.extend(effects)
        decoders.extend(rows)
        primary = next(row for row in effects if row["switch"] == 1
                       and row["gap"] == cfg["training_gap"])
        elapsed = time.perf_counter() - seed_start
        durations.append(dict(seed=seed, full_s=full_log[-1]["seconds"],
                              gated_s=gate_log[-1]["seconds"], total_s=elapsed))
        print(f"seed={seed}  D={primary['d_irrelevant']:.4f}  "
              f"sham={primary['sham_abs_d_irrelevant']:.4f}  "
              f"accuracy_gain={primary['accuracy_gain_pp']:.2f} pp  {elapsed:.2f}s", flush=True)
    write_summaries(out, performance, interventions, contrasts, decoders)
    write_rows(out / "duration_by_seed.csv", durations)
    write_json(out / "runtime.json", dict(
        started_utc=started, seconds=time.perf_counter() - start,
        python=platform.python_version(), numpy=np.__version__,
        system=platform.system(), machine=platform.machine(), blas_threads=1,
        config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
        protocol_sha256=hashlib.sha256(plan).hexdigest() if plan is not None else None,
    ))


if __name__ == "__main__":
    main()
