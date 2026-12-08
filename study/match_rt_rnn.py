"""Train rate networks to report whether a delayed probe matches a sample identity."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .io import load_config, rng_stream, write_json, write_rows
from .network import Adam, RateRNN


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def network(cfg, seed):
    model = RateRNN(3, cfg["hidden"], cfg["update_fraction"], rng_stream(seed, 71))
    # A near-identity initialization allows the cue to affect gradients after a long blank.
    w = model.params["recurrent"]
    w[:] = .85 * np.eye(w.shape[0], dtype=w.dtype) + .30 * w / .95
    return model


def sensory(rng, cue, match, cfg):
    sign = (2 * cue - 1).astype(np.float32)
    target = (2 * match - 1).astype(np.float32)
    shape = (cfg["stim_steps"], len(cue))
    def stimulus(identity, flag):
        x = np.zeros((*shape, 3), dtype=np.float32)
        x[:, :, 0] = identity + cfg["sensory_noise"] * rng.standard_normal(shape, dtype=np.float32)
        x[:, :, flag] = 1
        return x
    return stimulus(sign, 1), stimulus(sign * target, 2), target


def train_batch(model, opt, cfg, sample, probe, target, gaps):
    length, n, _ = sample.shape
    post = cfg["post_train"]
    onset = length + gaps
    trial = np.arange(n)
    inputs = np.zeros((int(onset.max()) + post, n, 3), dtype=np.float32)
    inputs[:length] = sample
    for k in range(length):
        inputs[onset + k, trial] = probe[k]
    y, h, tanh = model.forward(inputs)
    times = np.arange(len(y))[:, None]
    before = times < onset
    after = (times >= onset) & (times < onset + post)
    # Every trial gets equal total pre-probe weight, even when the silence lasts longer.
    dy = np.asarray(2 * cfg["wait_loss"] / n * before * y / onset, dtype=np.float32)
    dy += 2 / (n * post) * after * (y - target)
    norm = opt.update(model.backward(inputs, h, tanh, dy))
    pred = y[onset + post - 1, trial]
    return float(np.mean((pred > 0) == (target > 0))), float(norm)


def train(cfg, seed):
    models = [network(cfg, seed) for _ in range(3)]
    opts = [Adam(m.params, cfg["learning_rate"], cfg["clip_norm"]) for m in models]
    stimuli, schedule = rng_stream(seed, 72), rng_stream(seed, 73)
    n = cfg["batch"]
    if n % 40:
        raise ValueError("A batch must be divisible by 40 to balance frequency within each physical cell.")
    cue = np.repeat([0,1], n//2)
    match = np.tile(np.repeat([0,1], n//4), 2)
    logs = []
    exposure = np.zeros((3,2,2,2), dtype=np.int64)
    for step in range(1, cfg["updates"] + 1):
        target_gaps = np.asarray(cfg["gaps"])
        fraction = min(1., step / cfg["warmup"])
        current = np.rint(np.array([2,4]) + fraction * (target_gaps - [2,4])).astype(int)
        sample, probe, target = sensory(stimuli, cue, match, cfg)
        rank = np.empty(n, dtype=int)
        for start in range(0,n,n//4):
            rank[start:start+n//4] = schedule.permutation(n//4)
        frequent = rank < (n//4 * 4//5)
        short_sets = ((cue == 0) == frequent, (cue == 1) == frequent, rank < n//8)
        for m, short in enumerate(short_sets):
            index = (~short).astype(int)
            if step > cfg["warmup"]:
                np.add.at(exposure[m], (cue,match,index), 1)
            accuracy, norm = train_batch(models[m], opts[m], cfg, sample, probe, target, current[index])
            if step == 1 or step % 100 == 0 or step == cfg["updates"]:
                logs.append(dict(update=step, mapping=m, end_accuracy=accuracy, gradient_norm=norm))
    return models, exposure, logs


def pre_state(model, sample, gap):
    length, n, _ = sample.shape
    seq = np.zeros((length + gap, n, 3), dtype=np.float32)
    seq[:length] = sample
    return model.forward(seq)[1][-1]


def post_drive(model, probe, state, horizon):
    seq = np.zeros((horizon, probe.shape[1], 3), dtype=np.float32)
    seq[:len(probe)] = probe
    return model.forward(seq, initial=state)[0].T


def reference_means(cfg, models, seed):
    means = np.empty((2, 2, 2, cfg["hidden"]), dtype=np.float32)
    rng = rng_stream(seed, 74)
    for cue in (0,1):
        n = cfg["mean_trials"]
        sample, _, _ = sensory(rng, np.full(n, cue), np.zeros(n,int), cfg)
        for m, model in enumerate(models[:2]):
            for g, gap in enumerate(cfg["gaps"]):
                means[m,cue,g] = pre_state(model, sample, gap).mean(axis=0, dtype=np.float64)
    return means


def simulate(cfg, models, seed, split, means):
    is_test = split == "test"
    n = cfg["test_trials" if is_test else "cal_trials"]
    rng = rng_stream(seed, 76 if is_test else 75)
    horizon = cfg["post_test"]
    native = np.empty((3,2,2,2,n,horizon), dtype=np.float32)
    if is_test:
        edits = np.empty((2,2,2,2,n,horizon), dtype=np.float32)
        outside = np.empty((2,2,2,2), dtype=np.float64)
    for cue in (0,1):
        for match in (0,1):
            sample, probe, _ = sensory(rng, np.full(n,cue), np.full(n,match), cfg)
            for g, gap in enumerate(cfg["gaps"]):
                for m, model in enumerate(models):
                    state = pre_state(model, sample, gap)
                    native[m,g,cue,match] = post_drive(model, probe, state, horizon)
                    if is_test and m < 2 and ((m == cue) != (g == 0)):
                        shift = means[m,cue,1-g] - means[m,cue,g]
                        for j, direction in enumerate((1,-1)):
                            moved = state + direction * shift
                            edits[j,m,g,match] = post_drive(model, probe, moved, horizon)
                            outside[j,m,g,match] = (np.abs(moved)>1).mean()
    noise = rng_stream(seed, 78 if is_test else 77).standard_normal((2,2,n,horizon), dtype=np.float32)
    result = dict(native=native, decision_noise=noise)
    if is_test:
        result.update(edits=edits, outside=outside)
    return result


def save_trained_seed(cfg, seed, folder):
    models, exposure, logs = train(cfg, seed)
    means = reference_means(cfg, models, seed)
    np.savez_compressed(folder/"weights.npz", **{f"net{m}_{key}": a for m, model in enumerate(models)
                                                for key,a in model.params.items()})
    np.savez_compressed(folder/"training.npz", exposure=exposure, means=means)
    write_rows(folder/"training.csv", logs)
    return models, means


def run(config, plan, output):
    cfg = load_config(config)
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with TemporaryDirectory(dir=output.parent, prefix=".match-rt-") as temp:
        dest = Path(temp) / "result"
        (dest/"runs").mkdir(parents=True)
        (dest/"config.json").write_bytes(config.read_bytes())
        (dest/"protocol.md").write_bytes(plan.read_bytes())
        for seed in cfg["seeds"]:
            folder = dest/"runs"/str(seed)
            folder.mkdir()
            models, means = save_trained_seed(cfg, seed, folder)
            for split in ("cal","test"):
                np.savez_compressed(folder/(split+".npz"), **simulate(cfg,models,seed,split,means))
            print(f"Completed three delayed-match networks for seed {seed} ({perf_counter()-start:.1f}s)", flush=True)
        write_json(dest/"run.json", dict(config_sha256=digest(config), protocol_sha256=digest(plan),
                                         numpy=np.__version__, seconds=perf_counter()-start))
        dest.rename(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/match_rt.json"))
    parser.add_argument("--plan", type=Path, default=Path("docs/match_rt_protocol.md"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.config, args.plan, args.output)
