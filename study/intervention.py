"""Calibrate paired evidence directions and equal-norm random controls."""

import numpy as np

from .task import sample_pulses, trial


def fit_decoders(states, pulses, ridge):
    """Fit one affine probe per first context, with two evidence outputs."""
    first = pulses.first_context
    sums = pulses.prefix_sums()
    decoders = []
    for context in range(2):
        h = states[first == context].astype(np.float64)
        evidence = sums[first == context][:, [context, 1 - context]].astype(np.float64)
        mean = h.mean(axis=0)
        centered = h - mean
        cov = centered.T @ centered / h.shape[0]
        weights = np.linalg.solve(
            cov + ridge * np.eye(h.shape[1]), centered.T @ evidence / h.shape[0]
        )
        decoders.append((mean, weights, evidence.mean(axis=0)))
    return decoders


def calibrate(network, rng, length, count, ridge, sham_count):
    pulses = sample_pulses(rng, length, count, balanced=True)
    inputs, _, _, _ = trial(pulses, pulses.first_context, 0, 0, early_gate=False)
    _, states, _ = network.forward(inputs[:length])
    decoders = fit_decoders(states[-1], pulses, ridge)
    directions, shams = edit_directions(decoders, rng, sham_count)
    return directions, shams, decoders


def edit_directions(decoders, rng, sham_count):
    """Construct unit probe edits and matched random directions for each context."""
    directions, shams = [], []
    for _, weights, _ in decoders:
        gram = weights.T @ weights
        inverse = np.linalg.solve(gram, weights.T)
        basis, _ = np.linalg.qr(weights)
        random = rng.standard_normal((sham_count, weights.shape[0]))
        null_vectors = random - (random @ basis) @ basis.T
        null_vectors /= np.linalg.norm(null_vectors, axis=1, keepdims=True)
        matched_shams = np.linalg.norm(inverse, axis=1)[:, None, None] * null_vectors
        directions.append(inverse.astype(np.float32))
        shams.append(matched_shams.astype(np.float32))
    return np.stack(directions), np.stack(shams)


def paired_slope(network, remaining_inputs, states, vector, magnitude):
    plus = network.forward(remaining_inputs, states + magnitude * vector)[0][-1]
    minus = network.forward(remaining_inputs, states - magnitude * vector)[0][-1]
    return (plus - minus) / (2 * magnitude)


def decode_test(states, pulses, decoders):
    """R² by context and by old relevance, using held-out unedited states."""
    results = np.empty((2, 2))
    sums = pulses.prefix_sums()
    for context, (mean, weights, intercept) in enumerate(decoders):
        select = pulses.first_context == context
        target = sums[select][:, [context, 1 - context]]
        prediction = (states[select] - mean) @ weights + intercept
        results[context] = 1 - np.mean((prediction - target)**2, axis=0) / target.var(axis=0)
    return results
