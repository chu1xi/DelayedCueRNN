"""Audit the midpoint operation and the physical-cell estimates using dense RNN replays."""
import argparse
from math import comb
from pathlib import Path

import numpy as np

from .components import ARMS, ROOT, make_vectors, source_settings
from .io import load_config, read_rows, rng_stream
from .match_rt_rnn import digest, network, pre_state, sensory
from .verify_directions import dense_decision


def check_geometry(means, w, stored, vectors, tolerance):
    # An independent pseudoinverse construction uses the two cue contrasts as columns.
    differences = (means[1] - means[0]).T
    projection = differences @ np.linalg.pinv(differences, rcond=tolerance)
    np.testing.assert_allclose(stored, projection, atol=3e-7)
    np.testing.assert_allclose(stored @ stored, stored, atol=3e-7)
    d = means[:,1] - means[:,0]
    residual = d @ (np.eye(len(w)) - projection)
    np.testing.assert_allclose(vectors[:,1], residual, atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(vectors[:,2], d @ projection, atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(vectors[:,3], d, atol=2e-6)
    np.testing.assert_allclose(vectors[:,1] + vectors[:,2], vectors[:,3], atol=2e-6)
    np.testing.assert_array_equal(vectors[:,0], 0)
    np.testing.assert_array_equal(vectors[0,4:], vectors[1,4:])
    direction = vectors[0,1]
    shams = vectors[0,4:]
    np.testing.assert_allclose(shams @ projection, 0, atol=2e-6)
    np.testing.assert_allclose(shams @ w, direction @ w, atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(np.linalg.norm(shams, axis=1), np.linalg.norm(direction),
                               atol=2e-6, rtol=2e-6)
    # Under an exact full edit the two calibrated means must meet at the same midpoint.
    np.testing.assert_allclose(means[:,0] + vectors[:,3]/2, means[:,1] - vectors[:,3]/2, atol=2e-6)


def synthetic_edges(plan):
    e0, e1 = np.eye(6)[:2]
    for cue, time, readout in ((e0, e0, e1), (e0, e1, e1), (0*e0, e1, e0)):
        means = np.array([[0*e0, time], [cue, cue+time]])
        v, p = make_vectors(means, readout, 5, plan, 1357, 0)
        check_geometry(means, readout, p, v.astype(float), plan["rank_rtol"])


def all_costs(cells):
    # A physical cell has weight +1/8 if rare and -1/8 if usual; the two mappings are balanced.
    total = np.zeros(len(cells))
    for mapping, gap, cue, match in np.ndindex(2, 2, 2, 2):
        usual = (mapping == cue) == (gap == 0)
        total += (-1 if usual else 1) * cells[:,mapping,gap,cue,match] / 8
    return total


def verify_numeric(data, metrics, expected, quantile):
    for mode, idx, joint in (("correct",0,False), ("clipped",1,False), ("joint",0,True)):
        rows = data[idx]
        after = all_costs(rows[..., metrics.index("joint_edited_ms" if joint else "correct_median_ms")])
        before = all_costs(rows[..., metrics.index("joint_native_ms")]) if joint else after[0]
        drops = before - after
        sorted_null = sorted(abs(drops[len(ARMS):]))
        position = (len(sorted_null)-1) * quantile
        k = int(position)
        reference = sorted_null[k] + (position-k)*(sorted_null[min(k+1,len(sorted_null)-1)]-sorted_null[k])
        for key, number in (("primary_ms", drops[1]-reference), ("sham_q95", reference),
                            ("interaction", drops[3]-drops[2]-drops[1])):
            np.testing.assert_allclose(float(expected[mode][key]), number, atol=1e-9)


def verify_seed(source, folder, cfg, plan, manifest, cohort, seed, rows):
    for file, expected in manifest["seed_files"][str(seed)].items():
        assert digest(folder/file) == expected
    with np.load(source/"runs"/cohort/f"{seed}.npz", allow_pickle=False) as z:
        data, labels, vectors = z["by_cell"], z["metrics"].tolist(), z["vectors"]
        means, held = z["calibration_means"], z["test_means"]
        projectors, times, choices = z["projectors"], z["decision_ms"], z["choices"]
        selected = z["selected"]
        assert list(z["arm_names"][:4]) == list(ARMS)
        assert sum(z["arm_names"]=="sham") == manifest["sham_directions"]
    with np.load(folder/"training.npz", allow_pickle=False) as z:
        np.testing.assert_allclose(means, z["means"], atol=2e-6)
    verify_numeric(data, labels, rows, plan["quantile"])
    models = [network(cfg, seed) for _ in range(2)]
    with np.load(folder/"weights.npz", allow_pickle=False) as z:
        for m, model in enumerate(models):
            for name, param in model.params.items():
                param[:] = z[f"net{m}_{name}"]
            check_geometry(means[m].astype(float), model.params["readout"].astype(float), projectors[m],
                           vectors[m].astype(float), plan["rank_rtol"])
    n = manifest["trials_per_cell"]
    stimuli, noise_rng = (rng_stream(seed, plan[k]) for k in ("stimulus_stream", "decision_noise_stream"))
    independent_means = np.zeros_like(held)
    for cue in (0, 1):
        for match in (0, 1):
            sample, probe, _ = sensory(stimuli, np.full(n, cue), np.full(n, match), cfg)
            noise = noise_rng.standard_normal((n, cfg["post_test"]), dtype=np.float32)
            for m, model in enumerate(models):
                for g, gap in enumerate(cfg["gaps"]):
                    state = pre_state(model, sample, gap)
                    independent_means[m,cue,g] += state.mean(axis=0, dtype=np.float64) / 2
                    step = .5 if g == 0 else -.5
                    which = selected.tolist()
                    if (m,g,cue,match) == (0,0,0,0):
                        which.append(vectors.shape[2]-1)
                    for policy in (0, 1):
                        native_ok = choices[policy,0,m,g,cue,match] == match
                        native_time = times[policy,0,m,g,cue,match].astype(float)
                        for arm in which:
                            slot = np.flatnonzero(selected == arm)
                            take = min(24,n) if len(slot) else n
                            start = state[:take] + step * vectors[m,cue,arm]
                            if policy:
                                start = np.clip(start, -1, 1)
                            raw, rt = dense_decision(model, start, probe[:,:take], noise[:take],
                                                     manifest["decision"], cfg)
                            if len(slot):
                                pick = choices[policy,slot[0],m,g,cue,match]
                                all_time = times[policy,slot[0],m,g,cue,match].astype(float)
                                np.testing.assert_array_equal(raw, pick[:take])
                                np.testing.assert_allclose(rt, all_time[:take], atol=.006, rtol=2e-6)
                            else:
                                pick, all_time = raw, rt
                            correct = pick == match
                            joint = correct & native_ok
                            expected = data[policy,arm,m,g,cue,match]
                            for key, value in (("accuracy", correct.mean()), ("joint_fraction", joint.mean()),
                                               ("correct_median_ms", np.median(all_time[correct])),
                                               ("joint_native_ms", np.median(native_time[joint])),
                                               ("joint_edited_ms", np.median(all_time[joint]))):
                                np.testing.assert_allclose(expected[labels.index(key)], value, atol=.0015, rtol=2e-6)
    np.testing.assert_allclose(held, independent_means, atol=2e-7)


def verify(source, original, replication, fit):
    settings, decision = source_settings(original, replication, fit)
    manifest = load_config(source/"manifest.json")
    plan, summary = (load_config(source/f) for f in ("config.json","summary.json"))
    assert manifest["decision"] == decision
    for file, key in ((source/"protocol.md","protocol_sha256"), (source/"config.json","config_sha256"),
                      (fit/"predictions.json","fit_sha256"), (replication/"transfer.json","transfer_sha256")):
        assert digest(file) == manifest[key]
    synthetic_edges(plan)
    all_rows = read_rows(source/"by_seed.csv")
    for name, models, cfg in settings:
        seeds = manifest["cohorts"][name]
        assert seeds == (cfg["seeds"][:1] if manifest["quick"] else cfg["seeds"])
        for seed in seeds:
            rows = {r["mode"]: r for r in all_rows if r["cohort"] == name and int(r["seed"]) == seed}
            verify_seed(source, models/"runs"/str(seed), cfg, plan, manifest, name, seed, rows)
        group = summary["results"][name]
        vals = [float(r["primary_ms"]) for r in all_rows if r["cohort"] == name and r["mode"] == "correct"]
        p = group["correct"]["primary_ms"]
        np.testing.assert_allclose(p["mean"], np.mean(vals), atol=1e-9)
        if len(vals) > 1:
            rng = np.random.default_rng(plan["bootstrap_seed"])
            resamples = rng.choice(vals, size=(plan["bootstrap_draws"], len(vals)))
            np.testing.assert_allclose(np.percentile(resamples.mean(axis=1), [2.5,97.5]), p["ci95"], atol=1e-8)
        nonzero = [v for v in vals if abs(v)>1e-10]
        k = sum(v > 0 for v in nonzero)
        sign_p = sum(comb(len(nonzero), i) for i in range(k, len(nonzero)+1)) / 2**len(nonzero)
        np.testing.assert_allclose(p["p_sign"], sign_p, atol=1e-12)
        print(f"Verified {name}: {len(seeds)} seeds, archived geometry, dense replays, cell medians and the paired test.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT/"results/components")
    parser.add_argument("--original", type=Path, default=ROOT/"results/match_rt_network")
    parser.add_argument("--replication", type=Path, default=ROOT/"results/directions_replication")
    parser.add_argument("--fit", type=Path, default=ROOT/"results/match_rt_fit")
    a = parser.parse_args()
    verify(a.source, a.original, a.replication, a.fit)
