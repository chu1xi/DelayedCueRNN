"""Independently replay saved choices using the original dense RNN and audit matched directions."""

import argparse
from pathlib import Path

import numpy as np

from .directions import ROOT
from .io import load_config, read_rows, rng_stream
from .match_rt_fit import first_passage
from .match_rt_rnn import digest, network, post_drive, pre_state, sensory


def check_geometry(vectors, means, readout, labels, m, cue):
    g = int(m == cue)
    d = vectors[0]
    np.testing.assert_allclose(d, means[m, cue, 1-g] - means[m, cue, g], atol=2e-6)
    length = np.linalg.norm(d)
    np.testing.assert_allclose(np.linalg.norm(vectors[:-1], axis=-1), length, rtol=2e-6, atol=2e-6)
    ortho, matched = vectors[labels == "orthogonal"], vectors[labels == "readout"]
    np.testing.assert_allclose(ortho @ d / length**2, 0, atol=2e-6)
    r = readout / np.linalg.norm(readout)
    np.testing.assert_allclose(matched @ r, d @ r, atol=2e-6)
    parallel = (d @ r) * r
    np.testing.assert_allclose((matched - parallel) @ (d - parallel) / length**2, 0, atol=2e-6)
    content = means[m, 1-cue, g] - means[m, cue, g]
    np.testing.assert_allclose(vectors[1] / length, content / np.linalg.norm(content), atol=2e-6)
    neutral = means[2, cue, 1-g] - means[2, cue, g]
    np.testing.assert_allclose(vectors[-1], neutral, atol=2e-6)
    np.testing.assert_allclose(vectors[-2] / length, neutral / np.linalg.norm(neutral), atol=2e-6)


def dense_decision(model, state, probe, noise, decision, cfg):
    drive = post_drive(model, probe, state, cfg["post_test"])
    path = np.cumsum(drive + decision["sigma"] * noise, axis=-1)
    return first_passage(path, decision["bound"], cfg["dt_ms"])[:2]


def verify_seed(folder, cfg, plan, seed, manifest, source, summaries):
    file = source / "runs" / f"{seed}.npz"
    for name, value in manifest["source_files"][str(seed)].items():
        if value != digest(folder / name):
            raise ValueError(f"Source checkpoint has changed: {folder / name}")
    models = [network(cfg, seed) for _ in range(3)]
    with np.load(folder / "weights.npz", allow_pickle=False) as weights:
        for m, model in enumerate(models):
            for name, param in model.params.items():
                param[:] = weights[f"net{m}_{name}"]
    with np.load(file, allow_pickle=False) as z:
        axes, labels, means, selected = [z[k] for k in ("directions", "axis_labels", "calibration_means", "selected")]
        data, choices, times = [z[k] for k in ("by_cell", "choices", "decision_ms")]
        columns = z["metrics"].tolist()
        policies = z["policies"].tolist()
    rng = rng_stream(seed, 74)
    for cue in (0, 1):
        nref = cfg["mean_trials"]
        sample, _, _ = sensory(rng, np.full(nref, cue), np.zeros(nref, int), cfg)
        for m, model in enumerate(models):
            for g, gap in enumerate(cfg["gaps"]):
                expected = pre_state(model, sample, gap).mean(axis=0, dtype=np.float64)
                np.testing.assert_allclose(means[m, cue, g], expected, atol=2e-6)
    for policy, name in enumerate(policies):
        for population, metric in (("joint", "signed_ms"), ("all", "all_ms")):
            values = data[policy, ..., columns.index(metric)]
            target = float(values[0].mean())
            # Average match type within each context, then allow each null its own best sign.
            nulls = [[np.mean([abs(np.mean(values[i, m, cue])) for m in (0, 1) for cue in (0, 1)])
                      for i in np.flatnonzero(labels == k)] for k in ("orthogonal", "readout")]
            cutoff = max(np.percentile(null, 100 * plan["null_quantile"]) for null in nulls)
            archived = summaries[seed, name, population]
            np.testing.assert_allclose([target, cutoff, target-cutoff],
                                       [float(archived[k]) for k in ("timing", "random_reference",
                                                                     "over_random_reference")], atol=2e-6)
    n = manifest["trials_per_cell"]
    stimuli, noise_rng = (rng_stream(seed, plan[k]) for k in ("stimulus_stream", "noise_stream"))
    # Replay every saved axis family in each cell on its first 24 trials. On one physical
    # cell per seed also replay the LAST draw of each random family on ALL trials.
    for cue in (0, 1):
        for match in (0, 1):
            sample, probe, _ = sensory(stimuli, np.full(n, cue), np.full(n, match), cfg)
            noise = noise_rng.standard_normal((n, cfg["post_test"]), dtype=np.float32)
            for m in (0, 1):
                g = int(cue == m)
                vectors = axes[m, cue].astype(np.float64)
                check_geometry(vectors, means, models[m].params["readout"].astype(np.float64), labels, m, cue)
                check_axes = list(selected)
                if (m, cue, match) == (0, 0, 0):
                    check_axes += [np.flatnonzero(labels == name)[-1] for name in ("orthogonal", "readout")]
                for axis in check_axes:
                    is_saved = axis in selected
                    take = min(n, 24) if is_saved else n
                    model = models[2 if labels[axis].startswith("neutral") else m]
                    state = pre_state(model, sample[:, :take], cfg["gaps"][g])
                    for policy in range(2):
                        raw_choices, raw_times = [], []
                        for sign in (0, 1, -1):
                            start = state + sign * axes[m, cue, axis]
                            if policy and sign:
                                start = np.clip(start, -1, 1)
                            pick, time = dense_decision(model, start, probe[:, :take], noise[:take],
                                                       manifest["decision"], cfg)
                            raw_choices.append(pick)
                            raw_times.append(time)
                        if is_saved:
                            slot = np.flatnonzero(selected == axis)[0]
                            saved = choices[policy, slot, m, cue, match]
                            saved_time = times[policy, slot, m, cue, match]
                            np.testing.assert_array_equal(raw_choices, saved[:, :take])
                            np.testing.assert_allclose(raw_times, saved_time[:, :take], atol=.005, rtol=2e-6)
                            # All saved decisions contribute to this independent statistic.
                            raw_choices, raw_times = saved, saved_time.astype(np.float64)
                        joint = (np.asarray(raw_choices) == match).all(axis=0)
                        difference = (raw_times[2] - raw_times[1]) / 2
                        stats = data[policy, axis, m, cue, match]
                        for key, expected in (("signed_ms", difference[joint].mean()),
                                              ("all_ms", difference.mean()), ("joint_correct", joint.mean())):
                            np.testing.assert_allclose(stats[columns.index(key)], expected, atol=.001, rtol=2e-6)


def verify(source, network_dir, fit):
    manifest = load_config(source / "manifest.json")
    cfg = load_config(network_dir / "config.json")
    plan = load_config(source / "config.json")
    for path, key in ((source/"config.json", "config_sha256"), (source/"protocol.md", "protocol_sha256"),
                      (network_dir/"config.json", "network_config_sha256"), (fit/"predictions.json", "fit_sha256")):
        if digest(path) != manifest[key]:
            raise ValueError(f"Input has changed: {path}")
    frozen = load_config(fit / "predictions.json")
    assert frozen["decision"] == manifest["decision"]
    rows = read_rows(source / "by_seed.csv")
    summaries = {(int(r["seed"]), r["policy"], r["population"]): r for r in rows}
    for seed in manifest["seeds"]:
        verify_seed(network_dir/"runs"/str(seed), cfg, plan, seed, manifest, source, summaries)
    summary = load_config(source/"summary.json")
    sample = [float(summaries[s, "exact", "joint"]["over_random_reference"]) for s in manifest["seeds"]]
    expected = summary["results"]["exact_joint"]["over_random_reference"]
    np.testing.assert_allclose(np.mean(sample), expected["mean"], atol=1e-9)
    if len(sample) > 1:
        rng = np.random.default_rng(plan["bootstrap_seed"])
        draws = rng.choice(sample, size=(plan["bootstrap_draws"], len(sample)), replace=True)
        np.testing.assert_allclose(np.percentile(draws.mean(axis=1), [2.5, 97.5]), expected["ci95"], atol=1e-8)
    print(f"Verified calibration, both matched geometries, dense trial replays, null percentiles "
          f"and the paired primary estimate for {len(sample)} independent seeds.")


def verify_replication(replication, original, fit):
    transfer = load_config(replication / "transfer.json")
    for file, key in ((replication/"protocol.md", "replication_protocol_sha256"),
                      (replication/"seed_config.json", "seed_config_sha256"),
                      (replication/"directions/protocol.md", "direction_protocol_sha256"),
                      (original/"config.json", "original_config_sha256"),
                      (replication/"network/config.json", "new_config_sha256"),
                      (fit/"predictions.json", "fixed_readout_sha256")):
        if digest(file) != transfer[key]:
            raise ValueError(f"Replication input has changed: {file}")
    original_cfg = load_config(original/"config.json")
    new = load_config(replication/"network/config.json")
    manifest = load_config(replication/"directions/manifest.json")
    planned = load_config(replication/"seed_config.json")["seeds"]
    actual = new["seeds"]
    assert original_cfg["seeds"] == transfer["original_seeds"]
    assert actual == manifest["seeds"] == transfer["replication_seeds"]
    assert actual == (planned[:1] if manifest["quick"] else planned)
    assert original_cfg == dict(new, seeds=original_cfg["seeds"])
    assert not set(actual).intersection(original_cfg["seeds"])
    assert digest(original/"protocol.md") == digest(replication/"network/protocol.md")
    budget = (new["updates"] - new["warmup"]) * new["batch"] // 4
    for seed in actual:
        with np.load(replication/"network/runs"/str(seed)/"training.npz", allow_pickle=False) as z:
            counts = z["exposure"]
        for m in range(3):
            for cue in (0, 1):
                for gap in (0, 1):
                    probability = .5 if m == 2 else (.8 if (cue == m) == (gap == 0) else .2)
                    np.testing.assert_array_equal(counts[m,cue,:,gap], [round(budget*probability)] * 2)
    verify(replication/"directions", replication/"network", fit)
    print("Verified disjoint training seeds, unchanged training settings, exposures and the transferred readout.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT/"results/directions")
    parser.add_argument("--network", type=Path, default=ROOT/"results/match_rt_network")
    parser.add_argument("--fit", type=Path, default=ROOT/"results/match_rt_fit")
    parser.add_argument("--replication-root", type=Path, help="Audit an independent-seed run with the original donor")
    args = parser.parse_args()
    if args.replication_root is not None:
        verify_replication(args.replication_root, args.network, args.fit)
    else:
        verify(args.source, args.network, args.fit)
