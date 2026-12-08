"""Exploratory, delay-specific decoding on frozen trained networks."""

import argparse
from pathlib import Path

import numpy as np

from .intervention import decode_test, fit_decoders
from .io import load_config, rng_stream, write_rows
from .metrics import group_stats
from .network import RateRNN
from .task import Pulses, sample_pulses, trial


def states_at_cue(net, pulses, length, gap):
    x = trial(pulses, pulses.first_context, 0, gap, early_gate=False)[0]
    return net.forward(x[:length + gap])[1][-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    cfg = load_config(args.results / "config.json")
    length = cfg["pulses_per_phase"]
    rows = []
    for seed in cfg["seeds"]:
        run = args.results / "runs" / str(seed)
        net = RateRNN(5, cfg["hidden"], cfg["update_fraction"], rng_stream(seed, 1))
        with np.load(run / "weights.npz") as weights:
            for name in net.params:
                net.params[name][:] = weights[f"full_{name}"]
        with np.load(run / "trials.npz") as data:
            test = Pulses(data["prefix"], data["suffix"], data["first_context"])
        calibration = sample_pulses(
            rng_stream(seed, 3), length, cfg["calibration_trials"], balanced=True
        )
        for gap in cfg["test_gaps"]:
            train_states = states_at_cue(net, calibration, length, gap)
            test_states = states_at_cue(net, test, length, gap)
            decoders = fit_decoders(train_states, calibration, cfg["ridge"])
            r2 = decode_test(test_states, test, decoders)
            rows.append(dict(seed=seed, gap=gap, n=test.size,
                             old_relevant_r2=float(r2[:, 0].mean()),
                             old_irrelevant_r2=float(r2[:, 1].mean())))
    write_rows(out / "delay_probe_by_seed.csv", rows)
    write_rows(out / "delay_probe_summary.csv",
               group_stats(rows, ("gap",), ("old_relevant_r2", "old_irrelevant_r2")))
    print(f"Wrote exploratory delay probe tables to {out}")


if __name__ == "__main__":
    main()
