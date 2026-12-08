"""Build de-identified analysis counts from Zhou et al.'s two public dDMS experiments."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
import hashlib
from io import TextIOWrapper
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen
from zipfile import ZipFile

import numpy as np

from .io import load_config, write_json, write_rows

COHORTS = (("initial", "55896", "dDMS1_results.csv"), ("replication", "60241", "dDMS2_results.csv"))
ARMS = ("62hc", "cnz9", "vqup", "ze3r")
TIMES_MS = (1000, 2200)


@dataclass(frozen=True)
class Answer:
    number: int
    event: int
    time_ms: int
    usual: int
    match: int
    correct: int
    rt: float


def read_answers(archive, experiment):
    people = defaultdict(dict)
    repeats = Counter()
    for arm in ARMS:
        name = f"data_osf2/data_exp_{experiment}-v2_task-{arm}.csv"
        with archive.open(name) as binary, TextIOWrapper(binary, encoding="utf-8-sig", newline="") as file:
            for row in csv.DictReader(file):
                if row["Screen Name"] != "Probe" or row["Zone Type"] != "response_keyboard_single":
                    continue
                person = people[row["Participant Private ID"]]
                number = int(row["Trial Number"])
                practice = row["randomise_trials"] in ("11", "12")
                if practice != (number <= 16):
                    raise ValueError("Trial index and practice marker disagree.")
                duration = int(row["delaySOA"]) - 150
                expected = {"predictEarly": 1000, "predictLate": 2200}[row["cuePrediction"]]
                usual = {"valid": 1, "invalid": 0}[row["validity"]]
                if duration not in TIMES_MS or usual != int(duration == expected):
                    raise ValueError("Timing markers disagree with valid/reversed status.")
                correct = int(row["Correct"])
                if correct not in (0, 1) or correct + int(row["Incorrect"]) != 1:
                    raise ValueError("Unrecognized response coding.")
                obs = Answer(number, int(row["Event Index"]), duration, usual,
                             {"match": 1, "nonMatch": 0}[row["matchType"]], correct,
                             float(row["Reaction Time"]))
                if number in person:
                    previous = person[number]
                    if (previous.time_ms, previous.usual, previous.match) != (duration, usual, obs.match):
                        raise ValueError("Conflicting conditions in a repeated trial.")
                    repeats["practice" if practice else "formal"] += 1
                    if previous.event <= obs.event:
                        continue
                person[number] = obs
    return people, repeats


def rt_filter(formal):
    retained = set()
    for duration in TIMES_MS:
        for usual in (0, 1):
            cell = [a for a in formal if a.time_ms == duration and a.usual == usual and 100 <= a.rt <= 3000]
            if not cell:
                continue
            rt = np.asarray([a.rt for a in cell])
            sd = rt.std(ddof=1) if len(cell) > 1 else 0.0
            keep = np.abs(rt - rt.mean()) <= 4 * sd
            retained.update(a.number for a, ok in zip(cell, keep) if ok)
    return [a for a in formal if a.number in retained]


def condition_counts(person, cohort, analysis, subset):
    groups = defaultdict(list)
    for answer in subset:
        groups[answer.time_ms, answer.usual, answer.match].append(answer.correct)
    counts = []
    for duration in TIMES_MS:
        for usual in (0, 1):
            for match in (0, 1):
                answers = groups[duration, usual, match]
                counts.append(dict(cohort=cohort, person=person, analysis=analysis, delay_ms=duration,
                                   usual=usual, match=match, n=len(answers), correct=sum(answers)))
    return counts


def author_benchmark(path):
    # eE/eL denote expected early/late; column numbers give the actual gap.
    with path.open(encoding="utf-8-sig", newline="") as handle:
        table = list(csv.DictReader(handle))
    differences = []
    for row in table:
        costs = []
        for duration, common, uncommon in ((1000, "eE", "eL"), (2200, "eL", "eE")):
            for kind in ("match", "nonMatch"):
                def get_accuracy(expected):
                    return float(row[f"{kind}-{expected}-{duration}-Acc"])
                costs.append(get_accuracy(common) - get_accuracy(uncommon))
        differences.append(100 * np.mean(costs))
    return dict(n=len(differences), balanced_accuracy_usual_minus_rare_pp=float(np.mean(differences)))


def summarize_cohort(archive, experiment, cohort):
    people, duplicates = read_answers(archive, experiment)
    counters = Counter(consecutive_rare_within_block=0, rare_in_first_eight=0)
    participants, cells, rts = [], [], []
    for anonymous_index, source_id in enumerate(sorted(people), 1):
        events = people[source_id]
        tag = f"P{anonymous_index:03d}"
        practice = sum(k <= 16 for k in events)
        formal = sorted((a for k, a in events.items() if k > 16), key=lambda a: a.number)
        counters["unique_practice_trials"] += practice
        counters["unique_formal_trials"] += len(formal)
        if [a.number for a in formal] != list(range(17, 417)):
            participants.append(dict(cohort=cohort, person=tag, complete=0, eligible=0,
                                n_formal=len(formal), n_retained=0, exclusion="incomplete"))
            continue
        counters["complete_people"] += 1
        filtered = rt_filter(formal)
        total_counts = Counter((a.time_ms, a.usual) for a in formal)
        kept_counts = Counter((a.time_ms, a.usual) for a in filtered)
        low_accuracy = np.mean([a.correct for a in formal]) < .70
        sparse = any(kept_counts[d,u] < total_counts[d,u] / 2 for d in TIMES_MS for u in (0, 1))
        eligible = not (low_accuracy or sparse)
        reasons = [name for name, applies in (("accuracy", low_accuracy), ("retention", sparse)) if applies]
        participants.append(dict(cohort=cohort, person=tag, complete=1, eligible=int(eligible),
                            n_formal=len(formal), n_retained=len(filtered), exclusion=",".join(reasons)))
        cells.extend(condition_counts(tag, cohort, "all_complete", formal))
        if not eligible:
            continue
        counters["eligible_people"] += 1
        counters["eligible_formal_trials"] += len(formal)
        counters["eligible_rt_retained"] += len(filtered)
        cells.extend(condition_counts(tag, cohort, "primary", filtered))
        previous_usual = set()
        for i, answer in enumerate(formal):
            position = i % 80 + 1
            if position <= 8:
                counters["first_eight_trials"] += 1
                counters["rare_in_first_eight"] += (1 - answer.usual)
            if position > 1 and not formal[i-1].usual and not answer.usual:
                counters["consecutive_rare_within_block"] += 1
            if position >= 9 and formal[i-1].usual:
                previous_usual.add(answer.number)
        history = [a for a in filtered if a.number in previous_usual]
        counters["history_retained_trials"] += len(history)
        cells.extend(condition_counts(tag, cohort, "history", history))
        for duration in TIMES_MS:
            for usual in (0, 1):
                times = [a.rt for a in filtered if a.time_ms == duration and a.usual == usual and a.correct]
                median = float(np.median(times)) if times else ""
                rts.append(dict(cohort=cohort, person=tag, delay_ms=duration, usual=usual,
                                n_correct=len(times), median_correct_rt_ms=median))
    flow = dict(counters)
    flow.update(observed_people=len(people), duplicate_formal=duplicates["formal"],
                duplicate_practice=duplicates["practice"])
    return participants, cells, rts, flow


def prepare(source_dir, manifest, destination):
    if destination.exists():
        raise FileExistsError(f"Choose a fresh output directory: {destination}")
    source = load_config(manifest)
    for name, meta in source["files"].items():
        path = source_dir / name
        if path.stat().st_size != meta["bytes"] or hashlib.sha256(path.read_bytes()).hexdigest() != meta["sha256"]:
            raise ValueError(f"Public source file differs from the recorded OSF version: {name}")
    flow, benchmark = {}, {}
    participants, cells, rts = [], [], []
    with ZipFile(source_dir / "data_osf.zip") as archive:
        for cohort, experiment, table in COHORTS:
            subjects, counts, timing, flow[cohort] = summarize_cohort(archive, experiment, cohort)
            participants.extend(subjects)
            cells.extend(counts)
            rts.extend(timing)
            benchmark[cohort] = author_benchmark(source_dir / table)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent, prefix=".zhou-counts-") as temp:
        staging = Path(temp) / "data"
        staging.mkdir()
        write_rows(staging / "participants.csv", participants)
        write_rows(staging / "condition_counts.csv", cells)
        write_rows(staging / "response_times.csv", rts)
        write_json(staging / "flow.json", flow)
        write_json(staging / "authors_check.json", benchmark)
        staging.rename(destination)
    print(f"Wrote anonymized participant-level counts to {destination}")


def download(manifest, destination):
    for name, item in load_config(manifest)["files"].items():
        request = Request(item["url"], headers={"User-Agent": "DelayedCueRNN-course-reanalysis/1.0"})
        with urlopen(request, timeout=90) as stream, (destination / name).open("wb") as target:
            shutil.copyfileobj(stream, target)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--source-dir", type=Path, help="Directory containing the three original OSF files")
    inputs.add_argument("--download", action="store_true", help="Fetch the pinned public OSF files")
    parser.add_argument("--manifest", type=Path, default=Path("data/zhou2023/sources.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.download:
        with TemporaryDirectory(prefix="zhou-public-data-") as temp:
            download(args.manifest, Path(temp))
            prepare(Path(temp), args.manifest, args.output)
    else:
        prepare(args.source_dir, args.manifest, args.output)
