"""Score the shared timing contrast separately in human participants and trained networks."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from .io import indexed, load_config, read_rows, write_json, write_rows
from .timing_stats import IDEAL, paired_uncertainty
from .zhou_behavior import COHORTS, TIMES_MS


def effect(values, cfg):
    observations = np.asarray(values, dtype=np.float64)
    observations = np.where(np.abs(observations) < 1e-10, 0.0, observations)
    s = paired_uncertainty(observations, cfg["bootstrap_seed"], cfg["bootstrap_resamples"])
    return dict(n=s["n"], mean=s["mean_reduction"], sd=s["sd_reduction"],
                positive=s["positive"], zero=int((observations == 0).sum()), percentile95=s["percentile95"])


def human_scores(data, cfg):
    participants = read_rows(data / "participants.csv")
    cells = indexed(data / "condition_counts.csv",
                    ("cohort", "person", "analysis", "delay_ms", "usual", "match"))
    rt = indexed(data / "response_times.csv", ("cohort", "person", "delay_ms", "usual"))
    rows = []
    for p in participants:
        cohort, person = p["cohort"], p["person"]
        if p["complete"] != "1":
            continue
        analyses = ("primary", "history", "all_complete") if p["eligible"] == "1" else ("all_complete",)
        for analysis in analyses:
            accuracy = np.empty((2, 2, 2), dtype=np.float64)
            n_trials = 0
            for i, delay in enumerate(TIMES_MS):
                for usual in (0, 1):
                    for match in (0, 1):
                        cell = cells[cohort, person, analysis, str(delay), str(usual), str(match)]
                        n, correct = int(cell["n"]), int(cell["correct"])
                        if not 0 <= correct <= n:
                            raise ValueError("A cell has inconsistent trial counts.")
                        accuracy[i, usual, match] = correct / n if n else np.nan
                        n_trials += n
            if not np.all(np.isfinite(accuracy)):
                if analysis == "history":
                    continue
                raise ValueError("An included participant is missing a primary cell.")
            by_delay = 100 * (accuracy[:, 1].mean(axis=1) - accuracy[:, 0].mean(axis=1))
            rt_cost = ""
            if analysis == "primary":
                times = [[rt[cohort, person, str(d), str(u)]["median_correct_rt_ms"]
                          for u in (0, 1)] for d in TIMES_MS]
                if all(value != "" for cell in times for value in cell):
                    rt_cost = float(np.mean([float(rare) - float(usual) for rare, usual in times]))
            rows.append(dict(cohort=cohort, person=person, analysis=analysis, n_trials=n_trials,
                             rare_acc_pct=float(100 * accuracy[:, 0].mean()),
                             usual_acc_pct=float(100 * accuracy[:, 1].mean()),
                             gain_pp=float(by_delay.mean()), short_gain_pp=float(by_delay[0]),
                             long_gain_pp=float(by_delay[1]), correct_rt_cost_ms=rt_cost))
    summaries = {}
    for cohort, _, _ in COHORTS:
        summaries[cohort] = {}
        for analysis in ("primary", "history", "all_complete"):
            selected = [r for r in rows if r["cohort"] == cohort and r["analysis"] == analysis]
            result = dict(accuracy=effect([r["gain_pp"] for r in selected], cfg),
                          short_gain=effect([r["short_gain_pp"] for r in selected], cfg),
                          long_gain=effect([r["long_gain_pp"] for r in selected], cfg),
                          n_trials=sum(r["n_trials"] for r in selected),
                          usual_acc_pct=float(np.mean([r["usual_acc_pct"] for r in selected])),
                          rare_acc_pct=float(np.mean([r["rare_acc_pct"] for r in selected])))
            if analysis == "primary":
                timings = [r["correct_rt_cost_ms"] for r in selected if r["correct_rt_cost_ms"] != ""]
                result["correct_rt_cost_ms"] = effect(timings, cfg) if timings else None
            summaries[cohort][analysis] = result
    return rows, summaries


def model_scores(result_dir, cfg):
    detailed, pairs = [], []
    for seed in cfg["seeds"]:
        folder = result_dir / "runs" / str(seed)
        with np.load(folder / "trials.npz", allow_pickle=False) as data:
            outputs, slopes = data["prediction"], data["input_slope"]
            first, target = data["first_context"], data["switch_target"]
        by_frequency = defaultdict(list)
        for mapping in (0, 1):
            for index, gap in enumerate(cfg["gaps"]):
                for cue in (0, 1):
                    pick = first == cue
                    usual = int((cue == mapping) == (index == 0))
                    prediction = outputs[mapping, index][:, pick]
                    rule_slopes = slopes[mapping, index][:, pick].mean(axis=1, dtype=np.float64)
                    d = float(rule_slopes[1] - rule_slopes[0])
                    correct = ((prediction >= 0) == (target[:, pick] >= 0)).mean(axis=1)
                    cell = dict(seed=seed, short_cue=mapping, cue=cue, gap=gap, usual=usual,
                                n=int(pick.sum()), retro_acc=float(correct[1]), pro_acc=float(correct[0]),
                                input_d=d, error=abs(d - IDEAL))
                    detailed.append(cell)
                    by_frequency[usual].append(cell)
        row = {"seed": seed}
        for label, group in (("usual", 1), ("rare", 0)):
            for key in ("retro_acc", "pro_acc", "error"):
                row[f"{label}_{key}"] = float(np.mean([r[key] for r in by_frequency[group]]))
        row["gain_pp"] = 100 * (row["usual_retro_acc"] - row["rare_retro_acc"])
        row["pro_gain_pp"] = 100 * (row["usual_pro_acc"] - row["rare_pro_acc"])
        row["error_improvement"] = row["rare_error"] - row["usual_error"]
        pairs.append(row)
    summary = {key: effect([r[key] for r in pairs], cfg)
               for key in ("gain_pp", "pro_gain_pp", "error_improvement")}
    for label in ("usual", "rare"):
        for key in ("retro_acc", "pro_acc", "error"):
            name = f"{label}_{key}"
            summary[name] = float(np.mean([row[name] for row in pairs]))
    return detailed, pairs, summary


def build(human_data, model_data, output):
    cfg = load_config(model_data / "config.json")
    people, human = human_scores(human_data, cfg)
    cells, pairs, model = model_scores(model_data, cfg)
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "human_by_person.csv", people)
    write_rows(output / "model_by_condition.csv", cells)
    write_rows(output / "model_by_seed.csv", pairs)
    write_json(output / "summary.json", dict(human=human, model=model,
               authors_check=load_config(human_data / "authors_check.json"),
               flow=load_config(human_data / "flow.json")))
    print(f"Wrote human and model comparisons to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--human", type=Path, default=Path("data/zhou2023/counts"))
    parser.add_argument("--model", type=Path, default=Path("results/expectation_rnn"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.human, args.model, args.output)
