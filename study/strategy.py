"""Identify the evidence contributing to switched choices on the original saved trials."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .io import load_config, write_json, write_rows
from .strategy_perturb import write_paired_slopes
from .task import Pulses


RULES = ("prospective", "retrospective")
FIT_METRICS = ("intercept", "abs_intercept", "beta_first", "beta_other", "beta_late", "r2")
RATE_METRICS = ("acc", "agree_acc", "conflict_acc", "both_conflict_acc", "both_follow_pro_conflict",
                "both_follow_retro_conflict", "neither_conflict_acc", "conflict_fraction",
                "late_acc", "late_agree_acc", "late_conflict_acc",
                "always_pro_acc", "always_pro_agree_acc", "always_pro_conflict_acc",
                "match_late_conflict", "conflict_acc_late_support", "conflict_acc_late_oppose")
METRICS = FIT_METRICS + RATE_METRICS
BOOTSTRAP_SEED = 20261130
BOOTSTRAP_RESAMPLES = 20_000


def load_stimuli(path, is_timing):
    with np.load(path, allow_pickle=False) as saved:
        pulses = Pulses(saved["prefix"], saved["suffix"], saved["first_context"])
        targets = saved["target"][1] if is_timing else saved["switch_target"]
    first = pulses.first_context
    if (pulses.prefix.shape != pulses.suffix.shape or pulses.prefix.ndim != 3
            or pulses.prefix.shape[1:] != (len(first), 2)
            or not np.array_equal(np.unique(first), [0, 1])):
        raise ValueError(f"Unexpected pulse or initial-context layout in {path}")
    i = np.arange(pulses.size)
    prior = pulses.prefix_sums()
    late = pulses.suffix.sum(axis=0) / np.sqrt(len(pulses.suffix), dtype=np.float32)
    evidence = np.column_stack((prior[i, first], prior[i, 1 - first], late[i, 1 - first]))
    # In a switched context both requested rules have exactly the same late evidence.
    reconstructed = (evidence[:, :2].T + evidence[:, 2]) / np.sqrt(2, dtype=np.float32)
    if not np.array_equal(targets, reconstructed) or not np.isfinite(evidence).all():
        raise ValueError(f"Saved switched targets differ from the signed-pulse task in {path}")
    return evidence, first, targets >= 0


def evidence_fits(evidence, first, predictions):
    """Use one intercept and three slopes per physical initial context and rule."""
    fits = []
    for context in (0, 1):
        select = first == context
        design = np.column_stack((np.ones(select.sum()), evidence[select])).astype(np.float64)
        responses = predictions[:, select].T.astype(np.float64)
        coeff, _, rank, _ = np.linalg.lstsq(design, responses, rcond=None)
        if rank != design.shape[1]:
            raise ValueError("A physical context has a rank-deficient evidence design")
        total = np.sum((responses - responses.mean(axis=0))**2, axis=0)
        if np.any(total == 0):
            raise ValueError("A constant model output has no defined R²")
        r2 = 1 - np.sum((responses - design @ coeff)**2, axis=0) / total
        for j, rule in enumerate(RULES):
            fits.append(dict(context=context, rule=rule, context_n=int(select.sum()),
                             intercept=float(coeff[0, j]), abs_intercept=float(abs(coeff[0, j])),
                             beta_first=float(coeff[1, j]), beta_other=float(coeff[2, j]),
                             beta_late=float(coeff[3, j]), r2=float(r2[j])))
    return fits


def choice_scores(targets, predictions, late_choice):
    conflict = targets[0] != targets[1]
    agree = ~conflict
    choices = predictions >= 0
    correct = choices == targets
    n = len(late_choice)
    n_conflict = int(np.count_nonzero(conflict))
    n_agree = n - n_conflict
    if not n_conflict or not n_agree:
        raise ValueError("Both rule-conflict and rule-agreement stimuli are required")
    # Each conflict trial has four possible pairs of responses to the two separate prompts.
    both = np.count_nonzero(conflict & correct[0] & correct[1])
    same_pro = np.count_nonzero(conflict & correct[0] & ~correct[1])
    same_retro = np.count_nonzero(conflict & ~correct[0] & correct[1])
    neither = np.count_nonzero(conflict & ~correct[0] & ~correct[1])
    if both + same_pro + same_retro + neither != n_conflict:
        raise ValueError("Conflict response counts do not partition all conflict trials")
    output = []
    for j, truth in enumerate(targets):
        n_agree_correct = int(np.count_nonzero(agree & correct[j]))
        n_conflict_correct = int(np.count_nonzero(conflict & correct[j]))
        n_correct = n_agree_correct + n_conflict_correct
        late_correct = late_choice == truth
        pro_correct = targets[0] == truth
        support = conflict & late_correct
        oppose = conflict & ~late_correct
        n_support, n_oppose = int(support.sum()), int(oppose.sum())
        if not n_support or not n_oppose:
            raise ValueError("Late evidence must side with each rule on some conflict trials")
        n_support_correct = int(np.count_nonzero(support & correct[j]))
        n_oppose_correct = int(np.count_nonzero(oppose & correct[j]))
        output.append(dict(
            n=n, n_agree=n_agree, n_conflict=n_conflict, n_correct=n_correct,
            n_agree_correct=n_agree_correct, n_conflict_correct=n_conflict_correct,
            n_both_conflict_correct=int(both), n_both_follow_pro_conflict=int(same_pro),
            n_both_follow_retro_conflict=int(same_retro), n_neither_conflict_correct=int(neither),
            n_late_correct=int(late_correct.sum()), n_late_agree_correct=int(np.count_nonzero(agree & late_correct)),
            n_late_conflict_correct=n_support,
            n_always_pro_correct=int(pro_correct.sum()),
            n_always_pro_agree_correct=int(np.count_nonzero(agree & pro_correct)),
            n_always_pro_conflict_correct=int(np.count_nonzero(conflict & pro_correct)),
            n_conflict_late_support=n_support, n_conflict_late_oppose=n_oppose,
            n_conflict_correct_late_support=n_support_correct,
            n_conflict_correct_late_oppose=n_oppose_correct,
            acc=n_correct / n, agree_acc=n_agree_correct / n_agree,
            conflict_acc=n_conflict_correct / n_conflict, both_conflict_acc=both / n_conflict,
            both_follow_pro_conflict=same_pro / n_conflict,
            both_follow_retro_conflict=same_retro / n_conflict,
            neither_conflict_acc=neither / n_conflict, conflict_fraction=n_conflict / n,
            late_acc=float(late_correct.mean()), late_agree_acc=float(late_correct[agree].mean()),
            late_conflict_acc=n_support / n_conflict,
            always_pro_acc=float(pro_correct.mean()),
            always_pro_agree_acc=float(pro_correct[agree].mean()),
            always_pro_conflict_acc=float(pro_correct[conflict].mean()),
            match_late_conflict=float((choices[j, conflict] == late_choice[conflict]).mean()),
            conflict_acc_late_support=n_support_correct / n_support,
            conflict_acc_late_oppose=n_oppose_correct / n_oppose,
        ))
    return output


def score_condition(stimuli, predictions, gaps, source, condition, seed, rows, context_rows):
    evidence, first, targets = stimuli
    if (predictions.shape != (len(gaps), len(RULES), len(first))
            or not np.isfinite(predictions).all()):
        raise ValueError(f"Invalid archived predictions for {source}/{condition}/{seed}")
    late_choice = evidence[:, 2] >= 0
    for gap, outputs in zip(gaps, predictions):
        key = dict(source=source, condition=condition, seed=seed, gap=gap)
        fits = evidence_fits(evidence, first, outputs)
        context_rows.extend({**key, **fit} for fit in fits)
        choices = choice_scores(targets, outputs, late_choice)
        for rule, counts in zip(RULES, choices):
            separate = [fit for fit in fits if fit["rule"] == rule]
            estimates = {name: float(np.mean([fit[name] for fit in separate])) for name in FIT_METRICS}
            rows.append(dict(**key, rule=rule, **estimates, **counts))


def blocks(gaps, heldout, anchor):
    if len(set(gaps)) != len(gaps) or not heldout or not set(heldout + [anchor]) <= set(gaps):
        raise ValueError("Evaluation gaps must include distinct held-out gaps and the anchor")
    return {**{str(gap): [gap] for gap in gaps}, "heldout": heldout, "anchor": [anchor]}


def seed_arrays(rows, seeds, conditions, scored):
    indexed = {(r["seed"], r["condition"], r["gap"], r["rule"]): r for r in rows}
    cells, seed_rows = {}, []
    for condition in conditions:
        cells[condition] = {}
        for block, selected in scored.items():
            cells[condition][block] = {}
            for rule in RULES:
                observations = []
                for seed in seeds:
                    seed_cells = [indexed[seed, condition, gap, rule] for gap in selected]
                    mean = np.mean([[r[name] for name in METRICS] for r in seed_cells], axis=0)
                    observations.append(mean)
                    if block in ("heldout", "anchor"):
                        seed_rows.append(dict(source=rows[0]["source"], condition=condition, seed=seed,
                                              block=block, n_gaps=len(selected), rule=rule,
                                              **dict(zip(METRICS, mean))))
                cells[condition][block][rule] = np.stack(observations)
    return cells, seed_rows


def bootstrap_counts(n):
    # Use the same resampled seed indices for every condition, metric and contrast.
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draw = rng.integers(n, size=(BOOTSTRAP_RESAMPLES, n))
    return np.column_stack([(draw == i).sum(axis=1) for i in range(n)]).astype(np.float64)


def estimates(values, counts):
    n = len(values)
    mean = values.mean(axis=0)
    positive = np.count_nonzero(values > 0, axis=0)
    limits = np.quantile((counts @ values) / n, (0.025, 0.975), axis=0) if n > 1 else None
    return {name: dict(mean=float(mean[i]), ci95=None if limits is None else limits[:, i].tolist(),
                       n=n, positive=int(positive[i])) for i, name in enumerate(METRICS)}


def report_blocks(cells, counts):
    return {block: {rule: estimates(values, counts) for rule, values in rules.items()}
            for block, rules in cells.items()}


def paired_blocks(left, right, counts):
    return {block: {rule: estimates(left[block][rule] - right[block][rule], counts) for rule in RULES}
            for block in left}


def summarize(timing, followup, output):
    cfg = load_config(timing / "config.json")
    fcfg = load_config(followup / "config.json")
    layout = load_config(followup / "layout.json")
    if cfg != load_config(followup / "training_config.json") or tuple(layout["rules"]) != RULES:
        raise ValueError("The follow-up and original trials must come from the same switched-task models")
    seeds = cfg["seeds"]
    if not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Distinct training seeds are required")
    tgaps, fgaps = cfg["test_gaps"], fcfg["state_gaps"]
    grouping = {"timing": blocks(tgaps, cfg["heldout_gaps"], cfg["training_gap"]),
                "followup": blocks(fgaps, fcfg["score_state_gaps"], fcfg["anchor_gap"])}
    rows, context_rows = [], []
    checksums = load_config(followup / "checkpoint_sha256.json")
    for seed in seeds:
        folder = timing / "runs" / str(seed)
        stimuli = load_stimuli(folder / "test.npz", is_timing=True)
        for regime in ("fixed", "variable"):
            weight_file = folder / f"{regime}_weights.npz"
            if hashlib.sha256(weight_file.read_bytes()).hexdigest() != checksums[str(seed)][regime]:
                raise ValueError(f"Follow-up and timing weights differ for {seed}/{regime}")
            with np.load(folder / f"{regime}_trials.npz", allow_pickle=False) as raw:
                score_condition(stimuli, raw["prediction"][:, 1], tgaps, "timing", regime,
                                seed, rows, context_rows)
        folder = followup / "runs" / str(seed)
        stimuli = load_stimuli(folder / "stimuli.npz", is_timing=False)
        with np.load(folder / "state_fixed.npz", allow_pickle=False) as raw:
            prediction = raw["prediction"]
        for method in ("native", "mean"):
            selected = layout["state_methods"].index(method)
            score_condition(stimuli, prediction[:, selected], fgaps, "followup", method,
                            seed, rows, context_rows)

    summary = dict(seeds=seeds, bootstrap_seed=BOOTSTRAP_SEED,
                   bootstrap_resamples=BOOTSTRAP_RESAMPLES, rules=list(RULES),
                   blocks=grouping, contrasts={})
    counts = bootstrap_counts(len(seeds))
    averaged = []
    pairs = (("timing", "fixed", "variable", "variable_minus_fixed"),
             ("followup", "native", "mean", "mean_minus_native"))
    for source, before, after, contrast_name in pairs:
        subset = [row for row in rows if row["source"] == source]
        data, per_seed = seed_arrays(subset, seeds, (before, after), grouping[source])
        averaged.extend(per_seed)
        summary[source] = {c: report_blocks(data[c], counts) for c in (before, after)}
        summary["contrasts"][contrast_name] = paired_blocks(data[after], data[before], counts)
    write_rows(output / "by_seed_gap.csv", rows)
    write_rows(output / "fits_by_context.csv", context_rows)
    write_rows(output / "by_seed.csv", averaged)
    write_json(output / "summary.json", summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timing", type=Path, default=Path("results/timing"))
    parser.add_argument("--followup", type=Path, default=Path("results/followup"))
    parser.add_argument("--output", type=Path, required=True, help="A new output directory")
    args = parser.parse_args()
    output = args.output.resolve()
    if output.exists():
        parser.error(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".strategy-") as staging:
        results = Path(staging) / "analysis"
        results.mkdir()
        summarize(args.timing, args.followup, results)
        write_paired_slopes(args.timing, results)
        results.rename(output)
    print(f"Wrote evidence weights, conflict choices and paired input perturbations to {output}")


if __name__ == "__main__":
    main()
