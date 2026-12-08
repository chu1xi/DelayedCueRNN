"""Equalize components of the short/long pre-probe mean and measure natural timing costs."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .directions import ROOT, decisions, load_networks
from .io import load_config, rng_stream, write_json
from .match_rt_rnn import digest, pre_state, sensory

ARMS = ("native", "residual", "content_span", "full")
POLICIES = ("exact", "clipped")
METRICS = ("correct_median_ms", "joint_native_ms", "joint_edited_ms", "accuracy",
           "joint_fraction", "deadline", "outside_fraction")


def cue_basis(means, rtol):
    # Mean array is [cue, physical gap, neuron]. Rows of the returned matrix are orthonormal.
    contrast = means[1] - means[0]
    _, singular, rows = np.linalg.svd(contrast, full_matrices=False)
    return rows[singular > singular[0] * rtol]


def outside_span(values, basis):
    return values - (values @ basis.T) @ basis


def rotate_residual(residual, cue_space, readout, n, rng):
    """Rotate only the free component, preserving norm, the cue null, and signed output."""
    length = np.linalg.norm(residual)
    if length == 0:
        return np.zeros((n, len(residual)))
    free_output = outside_span(readout, cue_space)
    axes = list(cue_space)
    fixed = np.zeros_like(residual)
    if np.linalg.norm(free_output) > 1e-12 * np.linalg.norm(readout):
        axis = free_output / np.linalg.norm(free_output)
        axes.append(axis)
        fixed = np.dot(residual, axis) * axis
    free = residual - fixed
    radius = np.linalg.norm(free)
    if radius <= 1e-12 * length:
        return np.broadcast_to(residual, (n, len(residual))).copy()
    axes.append(free / radius)
    if len(axes) >= len(residual):
        raise ValueError("No free dimension is available for a matched rotation.")
    draws = outside_span(rng.standard_normal((n, len(residual))), np.stack(axes))
    norm = np.linalg.norm(draws, axis=1, keepdims=True)
    if (norm < 1e-12).any():
        raise ValueError("Unable to define a random control direction.")
    return fixed + radius * draws / norm


def make_vectors(means, readout, n, plan, seed, mapping):
    means = np.asarray(means, dtype=np.float64)
    basis = cue_basis(means, plan["rank_rtol"])
    full = means[:, 1] - means[:, 0]
    residual = outside_span(full.mean(axis=0), basis)
    rng = np.random.default_rng(np.random.SeedSequence([seed, plan["direction_stream"], mapping]))
    sham = rotate_residual(residual, basis, readout.astype(np.float64), n, rng)
    vectors = np.empty((2, len(ARMS) + n, means.shape[-1]), dtype=np.float32)
    vectors[:, 0] = 0
    vectors[:, 1] = residual
    vectors[:, 2] = full - residual
    vectors[:, 3] = full
    vectors[:, 4:] = sham
    return vectors, basis.T @ basis


def summarize_cell(choices, rt, capped, native_correct, native_time, match, outside):
    correct = choices == match
    joint = native_correct & correct
    if not np.all(joint.any(axis=-1)):
        raise ValueError("No common correct decisions in a physical cell.")
    return np.stack((np.nanmedian(np.where(correct, rt, np.nan), axis=-1),
                     np.nanmedian(np.where(joint, native_time, np.nan), axis=-1),
                     np.nanmedian(np.where(joint, rt, np.nan), axis=-1),
                     correct.mean(axis=-1), joint.mean(axis=-1),
                     capped.mean(axis=-1), outside), axis=-1)


def simulate_cell(model, state, probe, increments, delta, gap, match, decision, dt):
    n, arms = len(state), len(delta)
    keep = len(ARMS) + 1  # all substantive edits plus the first matched control
    metric = np.empty((2, arms, len(METRICS)))
    trial_choices = np.empty((2, keep, n), dtype=bool)
    trial_times = np.empty((2, keep, n), dtype=np.float32)
    native_choice, native_time, deadline = decisions(model, probe, state[None], increments, decision["bound"], dt)
    baseline = summarize_cell(native_choice, native_time, deadline, native_choice == match,
                              native_time, match, np.zeros(1))
    metric[:, 0] = baseline[0]
    trial_choices[:, 0] = native_choice
    trial_times[:, 0] = native_time
    half = .5 if gap == 0 else -.5
    for start in range(1, arms, 2):
        stop = min(start + 2, arms)
        updates = state + half * delta[start:stop, None, :]
        outside = (np.abs(updates) > 1).mean(axis=(1, 2))
        for policy, bounded in enumerate((updates, np.clip(updates, -1, 1))):
            if policy and not outside.any():
                metric[1, start:stop] = metric[0, start:stop]
                trial_choices[1, start:min(stop, keep)] = trial_choices[0, start:min(stop, keep)]
                trial_times[1, start:min(stop, keep)] = trial_times[0, start:min(stop, keep)]
                continue
            choices, rt, capped = decisions(model, probe, bounded, increments, decision["bound"], dt)
            metric[policy, start:stop] = summarize_cell(choices, rt, capped, native_choice == match,
                                                        native_time, match, outside)
            saved = max(0, min(stop, keep) - start)
            if saved:
                trial_choices[policy, start:start+saved] = choices[:saved]
                trial_times[policy, start:start+saved] = rt[:saved]
    return metric, trial_choices, trial_times


def run_seed(model_cfg, plan, seed, source, decision, target, n, shams):
    models, all_means = load_networks(model_cfg, seed, source)
    means = all_means[:2]
    edits, projectors = zip(*(make_vectors(means[m], models[m].params["readout"], shams, plan, seed, m)
                              for m in (0, 1)))
    vectors = np.stack(edits)
    test_means = np.zeros(means.shape, dtype=np.float64)
    arms = len(ARMS) + shams
    stats = np.empty((2, arms, 2, 2, 2, 2, len(METRICS)), dtype=np.float64)
    choices = np.empty((2, len(ARMS)+1, 2, 2, 2, 2, n), dtype=bool)
    times = np.empty(choices.shape, dtype=np.float32)
    stimuli, noise = (rng_stream(seed, plan[k]) for k in ("stimulus_stream", "decision_noise_stream"))
    for cue in (0, 1):
        for match in (0, 1):
            sample, probe, _ = sensory(stimuli, np.full(n, cue), np.full(n, match), model_cfg)
            increments = decision["sigma"] * noise.standard_normal((n, model_cfg["post_test"]), dtype=np.float32)
            for m in (0, 1):
                for g, gap in enumerate(model_cfg["gaps"]):
                    state = pre_state(models[m], sample, gap)
                    test_means[m, cue, g] += state.mean(axis=0, dtype=np.float64) / 2
                    score, selected, time = simulate_cell(models[m], state, probe, increments, vectors[m,cue],
                                                           g, match, decision, model_cfg["dt_ms"])
                    stats[:,:,m,g,cue,match] = score
                    choices[:,:,m,g,cue,match] = selected
                    times[:,:,m,g,cue,match] = time
    if not np.all(np.isfinite(stats)):
        raise FloatingPointError("Nonfinite state-equalization statistic.")
    np.savez_compressed(target, arm_names=[*ARMS, *(["sham"] * shams)], policies=list(POLICIES),
                        metrics=list(METRICS), vectors=vectors, projectors=np.stack(projectors),
                        calibration_means=means, test_means=test_means, by_cell=stats,
                        selected=np.arange(len(ARMS)+1), choices=choices, decision_ms=times)


def source_settings(original, replication, fit_dir):
    original_cfg = load_config(original/"config.json")
    rep_dir = replication/"network"
    rep_cfg = load_config(rep_dir/"config.json")
    frozen = load_config(fit_dir/"predictions.json")
    transfer = load_config(replication/"transfer.json")
    if not (frozen["config_sha256"] == transfer["original_config_sha256"] == digest(original/"config.json")
            and frozen["protocol_sha256"] == digest(original/"protocol.md") == digest(rep_dir/"protocol.md")
            and transfer["new_config_sha256"] == digest(rep_dir/"config.json")
            and transfer["fixed_readout_sha256"] == digest(fit_dir/"predictions.json")
            and original_cfg["seeds"] == frozen["seeds"] == transfer["original_seeds"]
            and rep_cfg["seeds"] == transfer["replication_seeds"]):
        raise ValueError("Checkpoint and decision-parameter provenance do not agree.")
    if set(original_cfg["seeds"]) & set(rep_cfg["seeds"]) or original_cfg != dict(rep_cfg, seeds=original_cfg["seeds"]):
        raise ValueError("The cohorts must have disjoint seeds and otherwise identical configurations.")
    return [("original", original, original_cfg), ("replication", rep_dir, rep_cfg)], frozen["decision"]


def run(original, replication, fit_dir, config, protocol, output, quick=False):
    from .components_stats import summarize
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    cohorts, decision = source_settings(original, replication, fit_dir)
    plan = load_config(config)
    prefix = "quick_" if quick else ""
    n, shams = (plan[prefix+k] for k in ("trials_per_cell", "sham_directions"))
    if n < 2 or shams < 2:
        raise ValueError("At least two trials and two matched controls are required.")
    output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with TemporaryDirectory(dir=output.parent, prefix=".components-") as temp:
        staged = Path(temp)/"result"
        staged.mkdir()
        (staged/"config.json").write_bytes(config.read_bytes())
        (staged/"protocol.md").write_bytes(protocol.read_bytes())
        groups, hashes = {}, {}
        for label, models, model_cfg in cohorts:
            seeds = model_cfg["seeds"][:1] if quick else model_cfg["seeds"]
            groups[label] = seeds
            folder = staged/"runs"/label
            folder.mkdir(parents=True)
            for seed in seeds:
                src = models/"runs"/str(seed)
                run_seed(model_cfg, plan, seed, src, decision, folder/f"{seed}.npz", n, shams)
                hashes[str(seed)] = {name: digest(src/name) for name in ("weights.npz", "training.npz")}
                print(f"Equalized {label} seed {seed} ({perf_counter()-start:.1f}s)", flush=True)
        write_json(staged/"manifest.json", dict(cohorts=groups, seed_files=hashes, trials_per_cell=n,
                   sham_directions=shams, decision=decision, fit_sha256=digest(fit_dir/"predictions.json"),
                   transfer_sha256=digest(replication/"transfer.json"), config_sha256=digest(config),
                   protocol_sha256=digest(protocol), quick=quick))
        summarize(staged, staged)
        staged.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original", type=Path, default=ROOT/"results/match_rt_network")
    parser.add_argument("--replication", type=Path, default=ROOT/"results/directions_replication")
    parser.add_argument("--fit", type=Path, default=ROOT/"results/match_rt_fit")
    parser.add_argument("--config", type=Path, default=ROOT/"configs/components.json")
    parser.add_argument("--protocol", type=Path, default=ROOT/"docs/components_protocol.md")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    run(args.original, args.replication, args.fit, args.config, args.protocol, args.output, args.quick)
