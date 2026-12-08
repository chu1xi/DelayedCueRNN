"""Distance-matched cue tests and cue-state interventions on frozen RNNs."""

import argparse
from datetime import datetime, timezone
import hashlib
from pathlib import Path
import tempfile
import time

import numpy as np

from .followup_stats import METHODS, MIDPOINT_GROUPS, summarize
from .io import load_config, rng_stream, write_json
from .network import RateRNN
from .task import sample_pulses, trial
from .timing import cue_states, shifted_input, targets


def frozen_model(path, cfg, seed):
    model = RateRNN(5, cfg["hidden"], cfg["update_fraction"], rng_stream(seed, 1))
    with np.load(path, allow_pickle=False) as checkpoint:
        for name, value in model.params.items():
            value[:] = checkpoint[name]
    return model


def possible_states(model, variants, gaps):
    # Axis 0 contains the intact, positively perturbed and negatively perturbed prefix.
    history = np.stack([cue_states(model, pulses, gaps) for pulses in variants])
    return {gap: history[:, i] for i, gap in enumerate(gaps)}


def switched_response(model, states, repeated_suffixes, epsilon):
    n_variants, n_trials, width = states.shape
    initial = states.reshape(n_variants * n_trials, width)
    native, slopes = [], []
    for suffix in repeated_suffixes:
        out = model.forward(suffix, initial)[0][-1].reshape(n_variants, n_trials)
        native.append(out[0])
        slopes.append((out[1] - out[2]) / (2 * epsilon))
    return np.stack(native), np.stack(slopes)


def state_components(current, anchor, offset):
    translated = current + offset
    reverse = current - offset
    return dict(native=current, mean=translated, deviation=anchor - offset,
                anchor=anchor, reverse=reverse, clipped=np.clip(translated, -1, 1),
                reverse_clipped=np.clip(reverse, -1, 1))


def state_test(model, calibration, test, states, cfg, suffixes, epsilon):
    gaps = cfg["state_gaps"]
    hist = cue_states(model, calibration, gaps)
    means = np.stack([hist[:, calibration.first_context == c].mean(axis=1, dtype=np.float64)
                      for c in (0, 1)], axis=1).astype(np.float32)
    anchor_idx = gaps.index(cfg["anchor_gap"])
    predictions = np.empty((len(gaps), len(METHODS), 2, test.size), dtype=np.float32)
    slopes = np.empty_like(predictions)
    outside = np.empty((len(gaps), len(METHODS)), dtype=np.float64)
    for i, gap in enumerate(gaps):
        offset = (means[anchor_idx] - means[i])[test.first_context]
        edits = state_components(states[gap], states[cfg["anchor_gap"]], offset)
        for j, method in enumerate(METHODS):
            condition = edits[method]
            predictions[i, j], slopes[i, j] = switched_response(model, condition, suffixes, epsilon)
            outside[i, j] = np.mean(np.abs(condition[0]) > 1)
    return dict(prediction=predictions, input_slope=slopes, outside_fraction=outside, means=means)


def validate(cfg, training):
    anchor, gaps = cfg["anchor_gap"], cfg["state_gaps"]
    if anchor != training["training_gap"] or anchor not in gaps:
        raise ValueError("The state reference must be the fixed model's training gap.")
    scored = cfg["score_state_gaps"]
    if len(set(gaps)) != len(gaps) or set(scored) != set(gaps) - {anchor}:
        raise ValueError("Specify all distinct non-reference state gaps for the primary calculation.")
    support = sorted(training["variable_gaps"])
    expected = [(lo, (lo + hi) // 2, hi) for lo, hi in zip(support, support[1:])]
    edges = [tuple(triple) for triple in cfg["midpoint_triples"]]
    if edges != expected or any(mid - lo != hi - mid for lo, mid, hi in edges):
        raise ValueError("Midpoints must lie exactly halfway between consecutive training delays.")
    streams = [cfg["calibration_stream"], cfg["test_stream"]]
    if min(streams) <= 6 or len(set(streams)) != 2:
        raise ValueError("Use distinct new streams outside the original experiment's streams.")


def record_seed(seed, cfg, training, paired, specialists, folder):
    length = training["pulses_per_phase"]
    epsilon = training["perturb_sd"]
    calibration = sample_pulses(rng_stream(seed, cfg["calibration_stream"]), length,
                                cfg["calibration_trials"], balanced=True)
    test = sample_pulses(rng_stream(seed, cfg["test_stream"]), length,
                         cfg["test_trials"], balanced=True)
    variants = (test, shifted_input(test, epsilon), shifted_input(test, -epsilon))
    suffixes = [np.tile(trial(test, 1 - test.first_context, rule, 0, False)[0][length:], (1, 3, 1))
                for rule in (0, 1)]
    folder.mkdir()
    np.savez_compressed(folder / "stimuli.npz", prefix=test.prefix, suffix=test.suffix,
                        first_context=test.first_context, switch_target=targets(test)[1])
    triples = cfg["midpoint_triples"]
    mids = [m for _, m, _ in triples]
    midpoint_predictions = np.empty((len(mids), len(MIDPOINT_GROUPS), 2, test.size), dtype=np.float32)
    midpoint_slopes = np.empty_like(midpoint_predictions)
    checksums = {}
    for regime in ("fixed", "variable"):
        path = paired / "runs" / str(seed) / f"{regime}_weights.npz"
        checksums[regime] = hashlib.sha256(path.read_bytes()).hexdigest()
        model = frozen_model(path, training, seed)
        gaps = sorted(set(cfg["state_gaps"] + (mids if regime == "variable" else [])))
        states = possible_states(model, variants, gaps)
        raw = state_test(model, calibration, test, states, cfg, suffixes, epsilon)
        np.savez_compressed(folder / f"state_{regime}.npz", **raw)
        if regime == "variable":
            j = MIDPOINT_GROUPS.index("variable")
            for i, gap in enumerate(mids):
                midpoint_predictions[i, j], midpoint_slopes[i, j] = switched_response(
                    model, states[gap], suffixes, epsilon)
    for trained in training["variable_gaps"]:
        path = specialists / "runs" / str(seed) / f"fixed_{trained}_weights.npz"
        checksums[f"specialist_{trained}"] = hashlib.sha256(path.read_bytes()).hexdigest()
        model = frozen_model(path, training, seed)
        relevant = [(i, mid, "lower" if trained == lo else "upper")
                    for i, (lo, mid, hi) in enumerate(triples) if trained in (lo, hi)]
        states = possible_states(model, variants, [mid for _, mid, _ in relevant])
        for i, gap, side in relevant:
            j = MIDPOINT_GROUPS.index(side)
            midpoint_predictions[i, j], midpoint_slopes[i, j] = switched_response(
                model, states[gap], suffixes, epsilon)
    np.savez_compressed(folder / "midpoint.npz", prediction=midpoint_predictions,
                        input_slope=midpoint_slopes)
    return checksums


def run(args, out):
    start = time.perf_counter()
    started = datetime.now(timezone.utc).isoformat()
    cfg, training = load_config(args.config), load_config(args.paired_run / "config.json")
    if training != load_config(args.specialists / "config.json"):
        raise ValueError("The schedule and specialist checkpoints use different configurations.")
    validate(cfg, training)
    out.mkdir()
    (out / "runs").mkdir()
    (out / "config.json").write_bytes(args.config.read_bytes())
    (out / "training_config.json").write_bytes((args.paired_run / "config.json").read_bytes())
    (out / "protocol.md").write_bytes(args.plan.read_bytes())
    (out / "sensitivity.md").write_bytes(args.sensitivity_plan.read_bytes())
    write_json(out / "layout.json", dict(state_methods=METHODS, midpoint_groups=MIDPOINT_GROUPS,
                                         rules=["prospective", "retrospective"]))
    digests = {}
    for seed in training["seeds"]:
        digests[str(seed)] = record_seed(seed, cfg, training, args.paired_run, args.specialists,
                                         out / "runs" / str(seed))
        print(f"Frozen follow-up seed {seed} ({time.perf_counter()-start:.1f}s)", flush=True)
    write_json(out / "checkpoint_sha256.json", digests)
    summarize(out, out)
    write_json(out / "runtime.json", dict(started_utc=started, seconds=time.perf_counter()-start,
               numpy=np.__version__, config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest(),
               plan_sha256=hashlib.sha256(args.plan.read_bytes()).hexdigest(),
               sensitivity_sha256=hashlib.sha256(args.sensitivity_plan.read_bytes()).hexdigest()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired-run", type=Path, required=True)
    parser.add_argument("--specialists", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/followup.json"))
    parser.add_argument("--plan", type=Path, default=Path("docs/followup_protocol.md"))
    parser.add_argument("--sensitivity-plan", type=Path, default=Path("docs/followup_sensitivity.md"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output.resolve()
    if out.exists():
        parser.error(f"Output already exists: {out}")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent, prefix=".followup-") as staging:
        result = Path(staging) / "result"
        run(args, result)
        result.rename(out)
    print(f"Wrote frozen follow-up results to {out}")


if __name__ == "__main__":
    main()
