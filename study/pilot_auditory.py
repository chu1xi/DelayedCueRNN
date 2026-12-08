"""Pilot second-order tone prediction against a same-width first-order control."""

import argparse
from datetime import datetime, timezone
from pathlib import Path
import time

import numpy as np

from .io import load_config, rng_stream, write_json, write_rows
from .network import Adam, RateRNN


def sample(rng, count, violation_rate, one_step):
    past = rng.choice([-1.0, 1.0], size=(2, count)).astype(np.float32)
    sign = past.prod(axis=0) * np.where(rng.random(count) < violation_rate, -1, 1)
    targets = (sign == 1).astype(np.float32)
    inputs = past.copy()[:, :, None]
    if one_step:
        inputs[0] = 0
    return inputs, targets, past


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.json").write_bytes(args.config.read_bytes())
    started = datetime.now(timezone.utc).isoformat()
    start = time.perf_counter()
    rows, logs = [], []
    for seed in cfg["seeds"]:
        for one_step, name in ((False, "two_tones"), (True, "last_tone_only")):
            net = RateRNN(1, cfg["hidden"], cfg["update_fraction"], rng_stream(seed, 1))
            opt = Adam(net.params, cfg["learning_rate"], cfg["clip_norm"])
            rng = rng_stream(seed, 2)
            for step in range(1, cfg["updates"] + 1):
                x, y, _ = sample(rng, cfg["batch_size"], cfg["violation_rate"], one_step)
                z, h, act = net.forward(x)
                grad = np.zeros_like(z)
                grad[-1] = (1 / (1 + np.exp(-z[-1])) - y) / y.size
                opt.update(net.backward(x, h, act, grad))
                if step == 1 or step % cfg["log_every"] == 0 or step == cfg["updates"]:
                    logs.append(dict(seed=seed, model=name, update=step,
                                     nll=float(np.mean(np.logaddexp(0, z[-1]) - y * z[-1]))))
            x, y, past = sample(rng_stream(seed, 4), cfg["test_trials"],
                                cfg["violation_rate"], one_step)
            z = net.forward(x)[0][-1]
            # Probe all four possible histories exactly, with the target symbol held fixed.
            probes = np.array([[-1, 1, -1, 1], [-1, -1, 1, 1]], dtype=np.float32)[:, :, None]
            if one_step:
                probes[0] = 0
            p = 1 / (1 + np.exp(-net.forward(probes)[0][-1]))
            rows.append(dict(
                seed=seed, model=name, n=y.size, accuracy=float(np.mean((z >= 0) == y)),
                nll=float(np.mean(np.logaddexp(0, z) - y * z)),
                p_high_parity_positive=float((p[0] + p[3]) / 2),
                p_high_parity_negative=float((p[1] + p[2]) / 2),
            ))
            np.savez_compressed(out / f"trials_{seed}_{name}.npz",
                                past=past, target=y, logit=z, probe_probability=p)
            print(rows[-1], flush=True)
    write_rows(out / "performance_by_seed.csv", rows)
    write_rows(out / "training.csv", logs)
    write_json(out / "runtime.json", dict(started_utc=started, seconds=time.perf_counter() - start))


if __name__ == "__main__":
    main()
