"""Compare pre-probe timing shifts against matched directions in frozen networks."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .io import load_config, rng_stream, write_json
from .match_rt_rnn import digest, network, pre_state, sensory

ROOT = Path(__file__).resolve().parents[1]
METRICS = ("signed_ms", "all_ms", "toward_faster_ms", "away_faster_ms", "joint_correct",
           "native_accuracy", "toward_accuracy", "away_accuracy", "outside_plus", "outside_minus",
           "norm_kept_plus", "norm_kept_minus", "deadline_plus", "deadline_minus")
POLICIES = ("exact", "clipped")


def unit(vector):
    length = np.linalg.norm(vector, axis=-1, keepdims=True)
    if np.any(length < 1e-12):
        raise ValueError("A direction is too small to define its orientation.")
    return vector / length


def direction_set(delta, content, neutral, readout, axes, rng):
    """Return changes in each network's own coordinates, before clipping."""
    timing, memory, baseline, w = [np.asarray(a, dtype=np.float64) for a in
                                    (delta, content, neutral, readout)]
    length = np.linalg.norm(timing)
    u, r = unit(timing), unit(w)
    normal = rng.standard_normal((axes, u.size))
    orthogonal = length * unit(normal - (normal @ u)[:, None] * u)

    parallel = np.dot(timing, r) * r
    residual = timing - parallel
    rotated = rng.standard_normal((axes, u.size))
    rotated -= (rotated @ r)[:, None] * r
    if np.linalg.norm(residual) > 1e-12 * length:
        residual_axis = unit(residual)
        rotated -= (rotated @ residual_axis)[:, None] * residual_axis
        matched = parallel + np.linalg.norm(residual) * unit(rotated)
    else:
        matched = np.broadcast_to(timing, rotated.shape)
    return np.vstack((timing, length * unit(memory), orthogonal, matched,
                      length * unit(baseline), baseline)).astype(np.float32)


def load_networks(cfg, seed, folder):
    models = [network(cfg, seed) for _ in range(3)]
    with np.load(folder / "weights.npz", allow_pickle=False) as weights:
        for i, model in enumerate(models):
            for name, param in model.params.items():
                param[:] = weights[f"net{i}_{name}"]
    # Recreate the v5 calibration stimuli, including the previously unused 50/50 means.
    rng = rng_stream(seed, 74)
    n = cfg["mean_trials"]
    means = np.empty((3, 2, 2, cfg["hidden"]), dtype=np.float32)
    for cue in (0, 1):
        sample, _, _ = sensory(rng, np.full(n, cue), np.zeros(n, dtype=int), cfg)
        for m, model in enumerate(models):
            for g, gap in enumerate(cfg["gaps"]):
                means[m, cue, g] = pre_state(model, sample, gap).mean(axis=0, dtype=np.float64)
    with np.load(folder / "training.npz", allow_pickle=False) as archive:
        np.testing.assert_allclose(means[:2], archive["means"], atol=2e-6, rtol=1e-6)
    return models, means


def decisions(model, probe, initial, increments, bound, dt):
    """First signed crossing for many edits. Finished paths no longer need network updates."""
    groups, trials, hidden = initial.shape
    h = np.ascontiguousarray(initial.reshape(-1, hidden))
    active = np.arange(len(h))
    trial = np.tile(np.arange(trials), groups)
    p = model.params
    cue_drive = probe @ p["input"] + p["bias"]
    rate = model.update_fraction
    total = np.zeros(len(h), dtype=np.float32)
    choices = np.empty(len(h), dtype=bool)
    capped = np.empty(len(h), dtype=bool)
    rt = np.empty(len(h), dtype=np.float64)
    horizon = increments.shape[-1]
    for t in range(horizon):
        drive = cue_drive[t, trial] if t < len(probe) else p["bias"]
        h = (1 - rate) * h + rate * np.tanh(drive + h @ p["recurrent"])
        level = total + ((h @ p["readout"] + p["intercept"]) + increments[trial, t])
        hit = np.abs(level) >= bound
        done = hit if t + 1 < horizon else np.ones_like(hit)
        pos = active[done]
        now, before = level[done], total[done]
        choices[pos] = now >= 0
        capped[pos] = ~hit[done]
        fraction = np.ones_like(now)
        np.divide(np.where(now >= 0, bound, -bound) - before, now - before,
                  out=fraction, where=hit[done])
        rt[pos] = np.where(hit[done], (t + fraction.astype(np.float64)) * dt, horizon * dt)
        keep = ~done
        if not keep.any():
            break
        h, active, trial, total = h[keep], active[keep], trial[keep], level[keep]
    return tuple(a.reshape(groups, trials) for a in (choices, rt, capped))


def cell_metrics(native, edited, match, outside, retained):
    # Edited arrays are [sign, direction, trial]. All three entries use identical trial IDs.
    choice, rt, deadline = edited
    native_choice, native_time, _ = native
    correct = choice == match
    jointly = (native_choice == match) & correct[0] & correct[1]
    count = jointly.sum(axis=-1)
    if (count == 0).any():
        raise ValueError("No common correct responses in a physical cell.")
    faster = ((native_time - rt) * jointly).sum(axis=-1) / count
    return np.stack(((faster[0] - faster[1]) / 2, (rt[1] - rt[0]).mean(axis=-1) / 2,
                     faster[0], faster[1], jointly.mean(axis=-1),
                     np.full(len(count), (native_choice == match).mean()),
                     *correct.mean(axis=-1), *outside, *retained, *deadline.mean(axis=-1)), axis=-1)


def run_cell(model, state, probe, increments, bound, dt, vectors, match, selection):
    count, n = len(vectors), len(state)
    native = decisions(model, probe, state[None], increments, bound, dt)
    values = np.empty((2, count, len(METRICS)), dtype=np.float64)
    choices = np.empty((2, len(selection), 3, n), dtype=bool)
    times = np.empty(choices.shape, dtype=np.float32)
    choices[:, :, 0] = native[0]
    times[:, :, 0] = native[1]
    signs = np.array([1, -1], dtype=np.float32)[:, None, None, None]
    for start in range(0, count, 4):
        stop = min(count, start + 4)
        slab = vectors[start:stop]
        moved = state + signs * slab[None, :, None, :]
        outside = (np.abs(moved) > 1).mean(axis=(-1, -2))
        lengths = np.linalg.norm(slab.astype(np.float64), axis=-1)
        for policy in range(2):
            edited = moved if policy == 0 else np.clip(moved, -1, 1)
            retained = np.ones((2, len(slab))) if policy == 0 else (
                np.linalg.norm(edited - state, axis=-1).mean(axis=-1, dtype=np.float64) / lengths)
            inputs = edited.reshape(-1, n, state.shape[-1])
            data = tuple(x.reshape(2, len(slab), n) for x in
                         decisions(model, probe, inputs, increments, bound, dt))
            values[policy, start:stop] = cell_metrics(native, data, match, outside, retained)
            for slot, axis in enumerate(selection):
                if start <= axis < stop:
                    choices[policy, slot, 1:] = data[0][:, axis - start]
                    times[policy, slot, 1:] = data[1][:, axis - start]
    return values, choices, times


def seed_experiment(net_cfg, cfg, seed, net_dir, decision, axes, n, destination):
    models, means = load_networks(net_cfg, seed, net_dir)
    labels = ["timing", "content"] + ["orthogonal"] * axes + ["readout"] * axes + [
        "neutral_matched", "neutral_natural"]
    total = len(labels)
    selection = np.array([0, 1, 2, 2 + axes, total - 2, total - 1])
    vectors = np.empty((2, 2, total, net_cfg["hidden"]), dtype=np.float32)
    for m in (0, 1):
        for cue in (0, 1):
            g = int(cue == m)  # Cue m usually predicts a short gap. Here the probe is rare.
            vectors[m, cue] = direction_set(
                means[m, cue, 1-g] - means[m, cue, g], means[m, 1-cue, g] - means[m, cue, g],
                means[2, cue, 1-g] - means[2, cue, g], models[m].params["readout"], axes,
                np.random.default_rng(np.random.SeedSequence([seed, cfg["axis_stream"], m, cue])))
    metric = np.empty((2, total, 2, 2, 2, len(METRICS)), dtype=np.float64)
    sample_choice = np.empty((2, len(selection), 2, 2, 2, 3, n), dtype=bool)
    sample_time = np.empty(sample_choice.shape, dtype=np.float32)
    stimuli, noise = (rng_stream(seed, cfg[k]) for k in ("stimulus_stream", "noise_stream"))
    for cue in (0, 1):
        for match in (0, 1):
            sample, probe, _ = sensory(stimuli, np.full(n, cue), np.full(n, match), net_cfg)
            increments = decision["sigma"] * noise.standard_normal((n, net_cfg["post_test"]), dtype=np.float32)
            for m in (0, 1):
                gap = net_cfg["gaps"][int(cue == m)]
                for idx, start, stop in ((m, 0, total-2), (2, total-2, total)):
                    model = models[idx]
                    state = pre_state(model, sample, gap)
                    picked = (start <= selection) & (selection < stop)
                    result, choice, rt = run_cell(model, state, probe, increments, decision["bound"],
                                                  net_cfg["dt_ms"], vectors[m,cue,start:stop], match,
                                                  selection[picked] - start)
                    metric[:,start:stop,m,cue,match] = result
                    sample_choice[:,picked,m,cue,match] = choice
                    sample_time[:,picked,m,cue,match] = rt
    if not np.isfinite(metric).all():
        raise FloatingPointError("Nonfinite intervention metric.")
    np.savez_compressed(destination, directions=vectors, calibration_means=means,
                        axis_labels=labels, selected=selection, metrics=list(METRICS),
                        policies=list(POLICIES), by_cell=metric, choices=sample_choice,
                        decision_ms=sample_time)


def run(network_dir, fit, config, protocol, output, quick=False, calibration_network=None):
    from .directions_stats import summarize
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    net_cfg = load_config(network_dir / "config.json")
    cfg = load_config(config)
    frozen = load_config(fit / "predictions.json")
    calibration_dir = network_dir if calibration_network is None else calibration_network
    source_cfg = load_config(calibration_dir / "config.json")
    if (frozen["config_sha256"] != digest(calibration_dir / "config.json")
            or frozen["protocol_sha256"] != digest(network_dir / "protocol.md")
            or frozen["seeds"] != source_cfg["seeds"]):
        raise ValueError("The supplied RT fit does not match this family of networks.")
    if calibration_network is not None:
        if set(source_cfg["seeds"]) & set(net_cfg["seeds"]) or source_cfg != dict(net_cfg, seeds=source_cfg["seeds"]):
            raise ValueError("Transfer requires new seeds with identical network and training settings.")
    axes, n = (cfg["quick_axes"], cfg["quick_trials_per_cell"]) if quick else (
        cfg["axes"], cfg["trials_per_cell"])
    seeds = net_cfg["seeds"][:1] if quick else net_cfg["seeds"]
    if axes < 2 or n < 2:
        raise ValueError("At least two axes and two trials are needed.")
    output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with TemporaryDirectory(prefix=".directions-", dir=output.parent) as tmp:
        stage = Path(tmp) / "result"
        (stage / "runs").mkdir(parents=True)
        (stage / "config.json").write_bytes(config.read_bytes())
        (stage / "protocol.md").write_bytes(protocol.read_bytes())
        sources = {}
        for seed in seeds:
            folder = network_dir / "runs" / str(seed)
            seed_experiment(net_cfg, cfg, seed, folder, frozen["decision"], axes, n, stage / "runs" / f"{seed}.npz")
            sources[str(seed)] = {name: digest(folder / name) for name in ("weights.npz", "training.npz")}
            print(f"Compared direction and training controls for seed {seed} ({perf_counter()-start:.1f}s)", flush=True)
        write_json(stage / "manifest.json", dict(seeds=seeds, axes=axes, trials_per_cell=n,
                   config_sha256=digest(config), protocol_sha256=digest(protocol), source_files=sources,
                   network_config_sha256=digest(network_dir / "config.json"), fit_sha256=digest(fit / "predictions.json"),
                   decision=frozen["decision"], quick=quick))
        summarize(stage, stage)
        stage.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network", type=Path, default=ROOT / "results/match_rt_network")
    parser.add_argument("--fit", type=Path, default=ROOT / "results/match_rt_fit")
    parser.add_argument("--config", type=Path, default=ROOT / "configs/directions.json")
    parser.add_argument("--protocol", type=Path, default=ROOT / "docs/directions_protocol.md")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--calibration-network", type=Path, help="Original network family for a fixed readout transfer")
    args = parser.parse_args()
    run(args.network, args.fit, args.config, args.protocol, args.output, args.quick, args.calibration_network)
