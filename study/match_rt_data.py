"""Derive eight matched choice/RT cells per participant from the public Zhou task logs."""

import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import numpy as np

from .io import indexed, load_config, write_rows
from .zhou_behavior import COHORTS, TIMES_MS, download, read_answers, rt_filter


def prepare(source_dir, output, manifest=Path("data/zhou2023/sources.json"),
            counts=Path("data/zhou2023/counts")):
    if output.exists():
        raise FileExistsError(f"Choose a new data directory: {output}")
    src = source_dir/"data_osf.zip"
    if hashlib.sha256(src.read_bytes()).hexdigest() != load_config(manifest)["files"][src.name]["sha256"]:
        raise ValueError("The OSF archive failed its recorded SHA-256 check.")
    subjects = indexed(counts/"participants.csv", ("cohort","person"))
    reference = indexed(counts/"condition_counts.csv",("cohort","person","analysis","delay_ms","usual","match"))
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=".rt-cells-") as temp, ZipFile(src) as z:
        stage = Path(temp)/"data"
        stage.mkdir()
        for cohort, code, _ in COHORTS:
            people, _ = read_answers(z, code)
            rows = []
            for i, source_id in enumerate(sorted(people),1):
                tag = f"P{i:03d}"
                subject = subjects[cohort,tag]
                if subject["eligible"] != "1":
                    continue
                eligible = rt_filter(sorted((a for a in people[source_id].values() if a.number>16),
                                            key=lambda a:a.number))
                if len(eligible) != int(subject["n_retained"]):
                    raise ValueError("Participant trial count differs from archived inclusion.")
                participant = []
                for gap in TIMES_MS:
                    for match in (0,1):
                        for usual in (0,1):
                            cell = [a for a in eligible if (a.time_ms,a.match,a.usual)==(gap,match,usual)]
                            times = [a.rt for a in cell if a.correct]
                            ref = reference[cohort,tag,"primary",str(gap),str(usual),str(match)]
                            if (len(cell),len(times)) != (int(ref["n"]),int(ref["correct"])):
                                raise ValueError("Eight-cell counts differ from the archived choice data.")
                            if not times:
                                continue
                            q1, median, q3 = np.quantile(times, (.25,.5,.75))
                            participant.append(dict(person=tag, gap_ms=gap, match=match, usual=usual,
                                                    n=len(cell), correct=len(times), q25_ms=float(q1),
                                                    median_ms=float(median), q75_ms=float(q3)))
                if len(participant)==8:
                    rows.extend(participant)
            write_rows(stage/(cohort+".csv"), rows)
        stage.rename(output)
    print(f"Wrote participant-level eight-cell summaries to {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--source-dir", type=Path)
    source.add_argument("--download", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.download:
        with TemporaryDirectory(prefix="zhou-match-rt-") as temp:
            download(Path("data/zhou2023/sources.json"),Path(temp))
            prepare(Path(temp),args.output)
    else:
        prepare(args.source_dir,args.output)
