"""Personalized discrete Hawkes likelihood and CORAL, Eqs. (2)–(12)."""
from dataclasses import dataclass
import math

import numpy as np
import torch


@dataclass(frozen=True)
class Policy:
    limit: float
    kappa: float
    delta: float
    gamma: float = 2.0
    cap: float = 100.0
    epsilon: float = 1e-6

    def __post_init__(self):
        if not (self.limit > 0 and self.kappa >= 0 and 0 < self.delta < 1
                and self.gamma >= 1 and self.cap > 0 and self.epsilon > 0):
            raise ValueError("Invalid CORAL hyperparameters")


@dataclass
class Parameters:
    mu: np.ndarray
    alpha: np.ndarray  # [destination, source]
    beta: np.ndarray  # one decay rate per destination


def fit_batch(histories, categories, epochs, device, initial=None, lr=0.01):
    """Independent user MLEs in one batch. Histories contain (category, engagement)."""
    batch = len(histories)
    lengths = torch.tensor([len(h) for h in histories], device=device)
    width = max(map(len, histories))
    if width == 0 or epochs < 1:
        raise ValueError("Fitting needs observations and positive epochs")
    cat = torch.zeros((batch, width), dtype=torch.long, device=device)
    event = torch.zeros_like(cat, dtype=torch.float32)
    for i, history in enumerate(histories):
        cats, events = zip(*history)
        cat[i, :len(history)] = torch.as_tensor(cats, device=device)
        event[i, :len(history)] = torch.as_tensor(events, device=device, dtype=event.dtype)

    if initial is None:
        initial = [Parameters(np.full(categories, 0.01),
                              np.eye(categories) * 0.5 + 1e-4,
                              np.ones(categories))] * batch
    raw = [torch.nn.Parameter(torch.as_tensor(
        np.stack([getattr(p, field) for p in initial]), dtype=torch.float32,
        device=device).clamp_min(1e-7).log()) for field in ('mu', 'alpha', 'beta')]
    optimizer = torch.optim.Adam(raw, lr=lr)

    def positive():
        return (raw[0].clamp(-16, math.log(10)).exp(),
                raw[1].clamp(-16, math.log(2)).exp(),
                raw[2].clamp(math.log(0.01), math.log(10)).exp())

    rows = torch.arange(batch, device=device)[:, None]
    time = torch.arange(width, device=device)
    # Each source event k contributes only at k+1, ..., T. Sum these
    # exponentials exactly for every destination, including zero remaining steps.
    remaining = (lengths[:, None] - 1 - time).clamp_min(0)
    for _ in range(epochs):
        optimizer.zero_grad(set_to_none=True)
        mu, alpha, beta = positive()
        decay_sum = -torch.expm1(-beta[:, :, None] * remaining[:, None, :])
        decay_sum = decay_sum / torch.expm1(beta[:, :, None])
        source_cols = alpha.transpose(1, 2)[rows, cat].transpose(1, 2)
        mass = lengths * mu.sum(1) + (source_cols * decay_sum * event[:, None, :]).sum((1, 2))
        mass.sum().backward()
        # Rebuild the small parameter graph after each block. Never exponentiate
        # negative lags or retain a full T-by-T graph for long histories.
        block = max(1, 1_000_000 // (width * batch))
        for start in range(0, width, block):
            sl = slice(start, start + block)
            mu, alpha, beta = positive()
            dest = cat[:, sl]
            lag = time[sl, None] - time[None, :]
            kernel = torch.exp(-beta[rows, dest][:, :, None] * lag.clamp_min(0))
            amp = alpha[rows[:, :, None], dest[:, :, None], cat[:, None, :]]
            past = (amp * kernel * (lag > 0) * event[:, None, :]).sum(-1)
            intensity = mu[rows, dest] + past
            (-(event[:, sl] * intensity.log()).sum()).backward()
        torch.nn.utils.clip_grad_norm_(raw, 10., error_if_nonfinite=True)
        optimizer.step()
    with torch.no_grad():
        arrays = [x.cpu().numpy() for x in positive()]
    if not all(np.isfinite(x).all() for x in arrays):
        raise FloatingPointError("Non-finite Hawkes parameters")
    return [Parameters(*values) for values in zip(*arrays)]


class CoralAgent:
    """One user and one policy trajectory. State at t contains actions before t."""

    def __init__(self, params, policy, horizon, weights=None, variant="full"):
        self.params = params
        self.variant = variant
        self.window = []
        self.policy = policy
        self.intensity = params.mu.astype(float).copy()
        self.decay = np.exp(-params.beta.astype(float))
        self.weights = np.ones_like(self.intensity) if weights is None else np.asarray(weights)
        if self.weights.shape != params.mu.shape or not np.all((self.weights >= 0) & (self.weights <= 1)):
            raise ValueError("Provide a weight in [0,1] per category")
        self.counts = np.zeros(len(params.mu), dtype=np.int64)
        self.violations = np.zeros_like(self.counts)
        self.rewards = np.zeros_like(self.intensity)
        self.t = 1
        self.horizon = horizon
        self.peak = self.saturation()

    def saturation(self, intensity=None):
        values = self.intensity if intensity is None else intensity
        return float(self.weights @ np.maximum(0., values - self.policy.gamma * self.params.mu))

    def next_intensity(self, category, engaged):
        # Eq. (2) gives even the newest event a lag of one at t+1.
        if self.variant == 'sma':
            window = self.window[-19:] + [(category, engaged)]
            counts = np.bincount([c for c, hit in window if hit], minlength=len(self.counts))
            return self.params.mu + counts / len(window)
        excess = self.intensity - self.params.mu
        if engaged:
            excess = excess + self.params.alpha[:, category]
        return self.params.mu + self.decay * excess

    def observe(self, category, engaged, reward):
        if not 0 <= reward <= 1:
            raise ValueError("Reward outside [0,1]")
        self.intensity = self.next_intensity(category, engaged)
        if self.variant == 'sma':
            self.window = self.window[-19:] + [(category, engaged)]
        d = self.saturation()
        self.peak = max(self.peak, d)
        self.counts[category] += 1
        self.rewards[category] += (reward - self.rewards[category]) / self.counts[category]
        self.violations[category] += int(d > self.policy.limit)
        self.t += 1
        return d

    def replay(self, history):
        for category, engaged in history:
            self.observe(category, engaged, float(engaged))
        return self

    def risk(self):
        n = np.maximum(self.counts, 1)
        p = self.violations / n
        log_term = math.log(2 * self.horizon * len(n) / self.policy.delta)
        bound = p + 3 * log_term / n
        if self.variant != 'no-risk':
            bound += np.sqrt(2 * p * (1 - p) * log_term / n)
        # Theorem 1 covers positive counts. Use the probability upper limit
        # for categories with no observations.
        return np.where(self.counts > 0, bound, 1.)

    def scores(self):
        cfg = self.policy
        penalty = min(cfg.cap, 1 / max(cfg.epsilon, cfg.limit - self.saturation()))
        bonus = cfg.kappa * np.sqrt(math.log(self.t) / np.maximum(1, self.counts))
        if self.variant == 'no-adaptive':
            penalty = cfg.cap if self.saturation() >= cfg.limit else 0.
        if self.variant == 'no-explore':
            bonus = 0.
        return self.rewards + bonus - penalty * self.risk()
