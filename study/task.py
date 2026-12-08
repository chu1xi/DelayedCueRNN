"""Cued two-stream evidence accumulation with two late rules."""

from dataclasses import dataclass

import numpy as np


@dataclass
class Pulses:
    prefix: np.ndarray
    suffix: np.ndarray
    first_context: np.ndarray

    @property
    def size(self):
        return self.first_context.size

    def prefix_sums(self):
        return self.prefix.sum(axis=0) / np.sqrt(self.prefix.shape[0], dtype=np.float32)


def sample_pulses(rng, length, size, balanced=False):
    prefix = rng.standard_normal((length, size, 2), dtype=np.float32)
    suffix = rng.standard_normal((length, size, 2), dtype=np.float32)
    if balanced:
        if size % 2:
            raise ValueError("Balanced evaluation requires an even trial count")
        context = rng.permutation(np.repeat(np.arange(2), size // 2))
    else:
        context = rng.integers(0, 2, size)
    return Pulses(prefix, suffix, context)


def trial(pulses, second_context, retrospective, gap, early_gate):
    length, batch, _ = pulses.prefix.shape
    first_context = pulses.first_context
    inputs = np.zeros((2 * length + gap, batch, 5), dtype=np.float32)
    inputs[:length, :, :2] = pulses.prefix
    inputs[:length, :, 2] = 2 * first_context - 1
    inputs[-length:, :, :2] = pulses.suffix
    inputs[-length:, :, 3] = 2 * second_context - 1
    inputs[-length:, :, 4] = 2 * retrospective - 1
    rows = np.arange(batch)
    if early_gate:
        inputs[:length, rows, 1 - first_context] = 0

    prefix_sums = pulses.prefix_sums()
    suffix_sums = pulses.suffix.sum(axis=0) / np.sqrt(length, dtype=np.float32)
    relevant = prefix_sums[rows, first_context]
    old_channel = np.where(retrospective, second_context, first_context)
    available = (old_channel == first_context) | (not early_gate)
    post = suffix_sums[rows, second_context]
    scale = np.sqrt(2, dtype=np.float32)
    final = (prefix_sums[rows, old_channel] + post) / scale
    oracle = (prefix_sums[rows, old_channel] * available + post) / scale
    return inputs, relevant, final, oracle
