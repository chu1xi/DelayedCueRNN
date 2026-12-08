"""Configuration, random streams, and small tabular outputs."""

import csv
import json
from pathlib import Path

import numpy as np


def rng_stream(seed, stream):
    return np.random.default_rng(np.random.SeedSequence([seed, stream]))


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def write_rows(path, rows):
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def indexed(path, keys):
    return {tuple(row[key] for key in keys): row for row in read_rows(path)}
