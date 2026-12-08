"""A small rate RNN and its NumPy backpropagation through time."""

import numpy as np


class RateRNN:
    def __init__(self, inputs, hidden, update_fraction, rng):
        basis, _ = np.linalg.qr(rng.standard_normal((hidden, hidden)))
        self.update_fraction = update_fraction
        self.params = {
            "input": (0.23 * rng.standard_normal((inputs, hidden))).astype(np.float32),
            "recurrent": (0.95 * basis).astype(np.float32),
            "bias": np.zeros(hidden, dtype=np.float32),
            "readout": (rng.standard_normal(hidden) / np.sqrt(hidden)).astype(np.float32),
            "intercept": np.zeros(1, dtype=np.float32),
        }

    def forward(self, inputs, initial=None):
        p = self.params
        steps, batch, _ = inputs.shape
        states = np.empty((steps + 1, batch, p["bias"].size), dtype=np.float32)
        activations = np.empty_like(states[1:])
        states[0] = 0 if initial is None else initial
        drive = inputs @ p["input"] + p["bias"]
        rate = self.update_fraction
        for t in range(steps):
            activations[t] = np.tanh(drive[t] + states[t] @ p["recurrent"])
            states[t + 1] = (1 - rate) * states[t] + rate * activations[t]
        outputs = states[1:] @ p["readout"] + p["intercept"]
        return outputs, states, activations

    def backward(self, inputs, states, activations, output_grad):
        p = self.params
        gradients = {key: np.zeros_like(value) for key, value in p.items()}
        gradients["readout"][:] = states[1:].reshape(-1, p["bias"].size).T @ output_grad.ravel()
        gradients["intercept"][0] = output_grad.sum()
        state_grad = np.zeros_like(states[0])
        rate = self.update_fraction
        for t in reversed(range(inputs.shape[0])):
            state_grad += output_grad[t, :, None] * p["readout"]
            drive_grad = rate * state_grad * (1 - activations[t] ** 2)
            gradients["input"] += inputs[t].T @ drive_grad
            gradients["recurrent"] += states[t].T @ drive_grad
            gradients["bias"] += drive_grad.sum(axis=0)
            state_grad = (1 - rate) * state_grad + drive_grad @ p["recurrent"].T
        return gradients


class Adam:
    def __init__(self, params, learning_rate, clip_norm):
        self.params = params
        self.learning_rate = learning_rate
        self.clip_norm = clip_norm
        self.moment = {key: np.zeros_like(value) for key, value in params.items()}
        self.variance = {key: np.zeros_like(value) for key, value in params.items()}
        self.step = 0

    def update(self, gradients):
        norm = np.sqrt(sum(float(np.sum(g * g)) for g in gradients.values()))
        if not np.isfinite(norm):
            raise FloatingPointError("Non-finite gradient")
        factor = min(1.0, self.clip_norm / max(norm, 1e-12))
        self.step += 1
        for key, param in self.params.items():
            grad = gradients[key] * factor
            self.moment[key] = 0.9 * self.moment[key] + 0.1 * grad
            self.variance[key] = 0.999 * self.variance[key] + 0.001 * grad**2
            first = self.moment[key] / (1 - 0.9**self.step)
            second = self.variance[key] / (1 - 0.999**self.step)
            param -= self.learning_rate * first / (np.sqrt(second) + 1e-8)
        return norm
