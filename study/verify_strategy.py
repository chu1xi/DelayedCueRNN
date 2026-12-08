"""Verify strategy tables and signed pulse perturbations from the original trials and weights."""
import argparse
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .io import load_config, read_rows


RULES = ("prospective", "retrospective")
CHANNELS = ("first", "other", "late")
FIT = ("intercept", "abs_intercept", "beta_first", "beta_other", "beta_late", "r2")
TOL = 2e-5  # The archive uses float32. Frozen dynamics below use float64.


def table(path, fields):
    records = read_rows(path)
    index = {tuple(row[key] for key in fields): row for row in records}
    if len(index) != len(records):
        raise ValueError(f"Duplicate condition in {path}")
    return index


def compare_row(row, values):
    for field, expected in values.items():
        if field == "n" or field.startswith("n_") or field == "context_n":
            np.testing.assert_equal(int(row[field]), expected, err_msg=field)
        else:
            np.testing.assert_allclose(float(row[field]), expected, atol=1e-9, rtol=1e-9,
                                       err_msg=field)


@dataclass
class Trials:
    prefix: np.ndarray
    suffix: np.ndarray
    context: np.ndarray
    evidence: np.ndarray
    truth: np.ndarray


def read_trials(path, target_name):
    with np.load(path, allow_pickle=False) as data:
        first, prefix, suffix = data["first_context"], data["prefix"], data["suffix"]
        target = data[target_name]
    if target_name == "target":
        target = target[1]
    row = np.arange(len(first))
    scale = np.sqrt(len(prefix), dtype=np.float32)
    old, late = prefix.sum(0) / scale, suffix.sum(0) / scale
    evidence = np.column_stack([old[row, first], old[row, 1 - first], late[row, 1 - first]])
    expected = (evidence[:, :2].T + evidence[:, 2]) / np.sqrt(2, dtype=np.float32)
    np.testing.assert_array_equal(target, expected)
    return Trials(prefix, suffix, first, evidence.astype(np.float64), expected >= 0)


def fit_context(evidence, score):
    # Centre before solving the three normal equations, then restore the intercept.
    x = evidence - evidence.mean(axis=0)
    y = score.astype(np.float64) - score.mean(dtype=np.float64)
    beta = np.linalg.solve(x.T @ x, x.T @ y)
    intercept = score.mean(dtype=np.float64) - evidence.mean(axis=0) @ beta
    residual = y - x @ beta
    return np.array([intercept, abs(intercept), *beta, 1 - residual @ residual / (y @ y)])


def choice_cells(trials, outputs, rule):
    truth = trials.truth[rule]
    output_choices = outputs >= 0
    correct = output_choices[rule] == truth
    agree = trials.truth[0] == trials.truth[1]
    conflict = ~agree
    late = trials.evidence[:, 2] >= 0
    pro = trials.truth[0]
    support = conflict & (late == truth)
    oppose = conflict & (late != truth)
    # The index orders two wrong, retrospective only, prospective only, both correct.
    pair = 2 * (output_choices[0] == pro).astype(int) + (output_choices[1] == trials.truth[1])
    neither, both_retro, both_pro, both = np.bincount(pair[conflict], minlength=4)
    counts = dict(n=len(truth), n_agree=int(agree.sum()), n_conflict=int(conflict.sum()),
                  n_correct=int(correct.sum()), n_agree_correct=int(correct[agree].sum()),
                  n_conflict_correct=int(correct[conflict].sum()), n_both_conflict_correct=both,
                  n_both_follow_pro_conflict=both_pro, n_both_follow_retro_conflict=both_retro,
                  n_neither_conflict_correct=neither, n_conflict_late_support=int(support.sum()),
                  n_conflict_late_oppose=int(oppose.sum()),
                  n_conflict_correct_late_support=int(correct[support].sum()),
                  n_conflict_correct_late_oppose=int(correct[oppose].sum()))
    rates = dict(acc=correct.mean(), agree_acc=correct[agree].mean(),
                 conflict_acc=correct[conflict].mean(), conflict_fraction=conflict.mean(),
                 both_conflict_acc=both / conflict.sum(), neither_conflict_acc=neither / conflict.sum(),
                 both_follow_pro_conflict=both_pro / conflict.sum(),
                 both_follow_retro_conflict=both_retro / conflict.sum(),
                 match_late_conflict=np.mean(output_choices[rule, conflict] == late[conflict]),
                 conflict_acc_late_support=correct[support].mean(),
                 conflict_acc_late_oppose=correct[oppose].mean())
    for name, choices in (("late", late), ("always_pro", pro)):
        for suffix, mask in (("", np.ones(len(truth), bool)), ("_agree", agree), ("_conflict", conflict)):
            successes = (choices[mask] == truth[mask])
            counts[f"n_{name}{suffix}_correct"] = int(successes.sum())
            rates[f"{name}{suffix}_acc"] = successes.mean()
    return counts, rates


def score_cells(source, condition, seed, gaps, trials, predictions, tables, reconstructed):
    gap_table, fit_table = tables
    for gap, outputs in zip(gaps, predictions, strict=True):
        for j, rule in enumerate(RULES):
            key = (source, condition, str(seed), str(gap), rule)
            fits = []
            for context in (0, 1):
                selected = trials.context == context
                fit = fit_context(trials.evidence[selected], outputs[j, selected])
                compare_row(fit_table[key + (str(context),)],
                            dict(context_n=int(selected.sum()), **dict(zip(FIT, fit))))
                fits.append(fit)
            counts, rates = choice_cells(trials, outputs, j)
            metrics = dict(**dict(zip(FIT, np.mean(fits, axis=0))), **rates)
            compare_row(gap_table[key], {**counts, **metrics})
            reconstructed[(source, condition, seed, gap, rule)] = metrics


def compare_stat(statistic, values, draws, atol=1e-9):
    np.testing.assert_equal(statistic["n"], len(values))
    np.testing.assert_allclose(statistic["mean"], np.mean(values), atol=atol, rtol=1e-9)
    if "positive" in statistic:
        np.testing.assert_equal(statistic["positive"], np.sum(values > 0))
    if len(values) == 1:
        np.testing.assert_equal(statistic["ci95"], None)
    else:
        endpoints = np.quantile(values[draws].mean(1), [0.025, 0.975])
        np.testing.assert_allclose(statistic["ci95"], endpoints, atol=atol, rtol=1e-9)


def stored_cells(summary, strategy, observations, configs):
    seeds = configs["timing"]["seeds"]
    draws = np.random.default_rng(summary["bootstrap_seed"]).integers(
        len(seeds), size=(summary["bootstrap_resamples"], len(seeds)))
    seed_table = table(strategy / "by_seed.csv", ("source", "condition", "seed", "block", "rule"))
    named = (("timing", "fixed", "variable", "variable_minus_fixed", "heldout_gaps", "training_gap"),
             ("followup", "native", "mean", "mean_minus_native", "score_state_gaps", "anchor_gap"))
    fields = list(next(iter(observations.values())))
    for source, before, after, contrast, heldout, anchor in named:
        cfg = configs[source]
        for block, gaps in (("heldout", cfg[heldout]), ("anchor", [cfg[anchor]])):
            np.testing.assert_array_equal(summary["blocks"][source][block], gaps)
            for rule in RULES:
                pairs = []
                for condition in (before, after):
                    values = []
                    for seed in seeds:
                        subset = [observations[source, condition, seed, gap, rule] for gap in gaps]
                        mean = np.mean([[r[k] for k in fields] for r in subset], axis=0)
                        row_key = (source, condition, str(seed), block, rule)
                        compare_row(seed_table[row_key], dict(n_gaps=len(gaps), **dict(zip(fields, mean))))
                        values.append(mean)
                    values = np.array(values)
                    pairs.append(values)
                    for i, key in enumerate(fields):
                        compare_stat(summary[source][condition][block][rule][key], values[:, i], draws)
                deltas = pairs[1] - pairs[0]
                for i, key in enumerate(fields):
                    compare_stat(summary["contrasts"][contrast][block][rule][key], deltas[:, i], draws)
    return draws


def advance(state, drives, recurrent, rate):
    for drive in drives:
        state = (1 - rate) * state + rate * np.tanh(drive + state @ recurrent)
    return state


def weights_from(path):
    with np.load(path, allow_pickle=False) as weights:
        return tuple(weights[key].astype(np.float64)
                     for key in ("input", "recurrent", "bias", "readout", "intercept"))


def phase_drives(trials, win, bias, subset=slice(None)):
    first = trials.context[subset, None]
    prefix = trials.prefix[:, subset].astype(float) @ win[:2] + (2 * first - 1) * win[2] + bias
    suffix = trials.suffix[:, subset].astype(float) @ win[:2] + (1 - 2 * first) * win[3] + bias
    return prefix, suffix


def replay(folder, seed, cfg, gaps, trials, run_slopes, store):
    """Direct dense recurrence, followed by signed perturbations in physical pulse coordinates."""
    first = trials.context
    late_channels = 1 - first
    length, n, _ = trials.prefix.shape
    epsilon = cfg["perturb_sd"]
    amplitude = epsilon / np.sqrt(length)
    for regime in ("fixed", "variable"):
        win, rec, bias, wout, bout = weights_from(folder / f"{regime}_weights.npz")
        with np.load(folder / f"{regime}_trials.npz", allow_pickle=False) as archive:
            archived = archive["prediction"][:, 1]
        rate = cfg["update_fraction"]
        prefix, suffix = phase_drives(trials, win, bias)
        # Per-pulse change in hidden drive equals the selected physical input row times delta/sqrt(L).
        old_directions = (win[first], win[late_channels])
        states = {}
        zero = np.zeros((n, len(bias)))
        for channel, sign in (("native", 0), ("first", 1), ("first", -1), ("other", 1), ("other", -1)):
            drives = prefix if sign == 0 else prefix + sign * amplitude * old_directions[CHANNELS.index(channel)]
            h = advance(zero, drives, rec, rate)
            for gap in range(max(gaps) + 1):
                if gap in gaps:
                    states[channel, sign, gap] = h
                h = (1 - rate) * h + rate * np.tanh(bias + h @ rec)
        for gap in gaps:
            for j, rule in enumerate(RULES):
                key = (str(seed), regime, str(gap), rule)
                derived = {}
                drive = suffix + (2 * j - 1) * win[4]
                normal = states["native", 0, gap]
                score = advance(normal, drive, rec, rate) @ wout + bout
                native = archived[cfg["test_gaps"].index(gap), j]
                np.testing.assert_allclose(score, native, rtol=TOL, atol=TOL)
                for channel in CHANNELS:
                    values = []
                    for sign in (1, -1):
                        h = normal if channel == "late" else states[channel, sign, gap]
                        post = drive + sign * amplitude * win[late_channels] if channel == "late" else drive
                        values.append(advance(h, post, rec, rate) @ wout + bout)
                    derived[channel] = float((values[0] - values[1]).mean() / (2 * epsilon))
                    np.testing.assert_allclose(derived[channel], float(run_slopes[key][channel]),
                                               rtol=TOL, atol=TOL, err_msg=f"{key}, {channel}")
                np.testing.assert_equal(int(run_slopes[key]["n"]), n)
                store[seed, regime, gap, rule] = derived


def replay_state_shift(checkpoint, trials, predictions, means, fcfg, methods, rate):
    """Check both rules on up to 16 trials per physical initial channel at every tested gap."""
    ix = np.concatenate([np.flatnonzero(trials.context == c)[:16] for c in (0, 1)])
    win, rec, bias, wout, bout = weights_from(checkpoint)
    prefix, suffix = phase_drives(trials, win, bias, ix)
    pre = advance(np.zeros((len(ix), len(bias))), prefix, rec, rate)
    ref = fcfg["state_gaps"].index(fcfg["anchor_gap"])
    for g, gap in enumerate(fcfg["state_gaps"]):
        state = advance(pre, [bias] * gap, rec, rate)
        shift = (means[ref] - means[g])[trials.context[ix]]
        for method, initial in (("native", state), ("mean", state + shift)):
            for rule in (0, 1):
                score = advance(initial, suffix + (2 * rule - 1) * win[4], rec, rate) @ wout + bout
                np.testing.assert_allclose(score, predictions[g, methods.index(method), rule][ix],
                                           rtol=TOL, atol=TOL)


def verify(timing, followup, strategy):
    cfg, fcfg = load_config(timing / "config.json"), load_config(followup / "config.json")
    summary = load_config(strategy / "summary.json")
    intervention = load_config(strategy / "perturbation_summary.json")
    layout = load_config(followup / "layout.json")
    roots = dict(timing=cfg, followup=fcfg)
    np.testing.assert_array_equal(summary["seeds"], cfg["seeds"])
    np.testing.assert_array_equal(intervention["seeds"], cfg["seeds"])
    np.testing.assert_array_equal(intervention["heldout_gaps"], cfg["heldout_gaps"])
    np.testing.assert_equal(intervention["epsilon"], cfg["perturb_sd"])
    np.testing.assert_equal(load_config(followup / "training_config.json"), cfg)
    keys = ("source", "condition", "seed", "gap", "rule")
    gap_table = table(strategy / "by_seed_gap.csv", keys)
    fit_table = table(strategy / "fits_by_context.csv", keys + ("context",))
    run_slopes = table(strategy / "perturbation_by_seed_gap.csv", ("seed", "regime", "gap", "rule"))
    obs, slopes = {}, {}
    gaps = sorted(set(cfg["heldout_gaps"] + [cfg["training_gap"]]))
    for seed in cfg["seeds"]:
        folder = timing / "runs" / str(seed)
        prior = read_trials(folder / "test.npz", "target")
        for regime in ("fixed", "variable"):
            with np.load(folder / f"{regime}_trials.npz", allow_pickle=False) as saved:
                predictions = saved["prediction"][:, 1]
            score_cells("timing", regime, seed, cfg["test_gaps"], prior, predictions,
                        (gap_table, fit_table), obs)
        replay(folder, seed, cfg, gaps, prior, run_slopes, slopes)
        checkpoint = folder / "fixed_weights.npz"
        folder = followup / "runs" / str(seed)
        extra = read_trials(folder / "stimuli.npz", "switch_target")
        with np.load(folder / "state_fixed.npz", allow_pickle=False) as saved:
            pred, means = saved["prediction"], saved["means"]
        anchor = fcfg["state_gaps"].index(fcfg["anchor_gap"])
        np.testing.assert_array_equal(pred[anchor, layout["state_methods"].index("native")],
                                      pred[anchor, layout["state_methods"].index("mean")])
        replay_state_shift(checkpoint, extra, pred, means, fcfg, layout["state_methods"],
                           cfg["update_fraction"])
        for mode in ("native", "mean"):
            j = layout["state_methods"].index(mode)
            score_cells("followup", mode, seed, fcfg["state_gaps"], extra, pred[:, j],
                        (gap_table, fit_table), obs)
    np.testing.assert_equal((len(gap_table), len(fit_table), len(run_slopes)),
                            (len(obs), 2 * len(obs), len(slopes)))
    draws = stored_cells(summary, strategy, obs, roots)
    for regime in ("fixed", "variable"):
        for block, levels in (("heldout", cfg["heldout_gaps"]), ("anchor", [cfg["training_gap"]])):
            for rule in RULES:
                for name in CHANNELS:
                    values = np.array([np.mean([slopes[s, regime, gap, rule][name] for gap in levels])
                                       for s in cfg["seeds"]])
                    compare_stat(intervention["effects"][regime][block][rule][name], values, draws, TOL)
    print("Verified physical-context slopes, conflict counts, strategy templates, anchor and "
          f"state-shift contrasts, and three pulse perturbations across {len(cfg['seeds'])} seed(s).")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--timing", type=Path, default=Path("results/timing"))
    cli.add_argument("--followup", type=Path, default=Path("results/followup"))
    cli.add_argument("--strategy", type=Path, default=Path("results/strategy"))
    args = cli.parse_args()
    verify(args.timing, args.followup, args.strategy)
