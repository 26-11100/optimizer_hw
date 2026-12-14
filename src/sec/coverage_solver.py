"""Maximum entropy with fixed mean difficulty and class exposure floors."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Solution:
    p: np.ndarray
    lam: float
    mu: np.ndarray
    evaluations: int
    sweeps: int


def solve(d, masks, target, rho=0.5):
    """masks[i,c] indicates image membership. Return only converged solutions.

    For fixed lambda, minimize log Z - mu @ floors over nonnegative mu
    by exact coordinate steps. The resulting mean is monotone in lambda.
    Bisection solves the outer equality. Assumes an interior target.
    """
    d = np.asarray(d, dtype=float)
    masks = np.asarray(masks, dtype=bool)
    if (d.ndim != 1 or not d.size or not np.isfinite(d).all()
            or masks.ndim != 2 or len(masks) != len(d)):
        raise ValueError("expected finite d[n] and masks[n,k]")
    if not (0 <= rho <= 1 and d.min() < target < d.max()):
        raise ValueError("require 0 <= rho <= 1 and min(d) < target < max(d)")
    indices = [np.flatnonzero(m) for m in masks.T]
    freq = masks.mean(axis=0)
    if (freq == 0).any():
        raise ValueError("relative coverage undefined for absent class")
    floors = rho * freq
    active = np.flatnonzero((floors > 0) & (freq < 1))
    mu = np.zeros(len(freq))
    evaluations = sweeps = 0

    def evaluate(lam):
        nonlocal evaluations, sweeps
        evaluations += 1
        z = lam * d
        for j in active:
            z[indices[j]] += mu[j]
        w = np.exp(z - z.max())
        total = w.sum()
        if active.size:
            for _ in range(200):
                sweeps += 1
                largest = 0.
                for j in active:
                    ix = indices[j]
                    part = w[ix].sum()
                    if part == 0 or part >= total:
                        raise ArithmeticError("degenerate weights, check target feasibility")
                    # Scaling class j by exp(delta) shifts its log odds by delta.
                    delta = np.log(floors[j] * (total - part) / ((1 - floors[j]) * part))
                    delta = max(-mu[j], delta)
                    mu[j] += delta
                    largest = max(largest, abs(delta))
                    if delta:
                        w[ix] *= np.exp(delta)
                        total += part * np.expm1(delta)
                if largest < 1e-10:
                    break
            else:
                raise ArithmeticError("coverage dual failed to converge")
        p = w / w.sum()
        return p, float((p * d).sum()) - target

    # A large change in lambda can make the previous class multipliers
    # saturate a rare class. Start each bracket probe at zero multipliers.
    step = 1. if target >= d.mean() else -1.
    for _ in range(16):
        mu.fill(0.)
        if step * evaluate(step)[1] >= 0:
            break
        step *= 2
    else:
        raise ValueError("cannot bracket target, check feasibility")
    lo, hi = sorted((0., step))
    mu.fill(0.)
    for _ in range(80):
        lam = (lo + hi) / 2
        p, err = evaluate(lam)
        if abs(err) <= 1e-10:
            slack = np.array([p[ix].sum() for ix in indices]) - floors
            if (np.any(slack < -1e-8 * freq) or np.any(abs(mu * slack) > 1e-9)
                    or not np.isfinite(p).all()):
                raise ArithmeticError("coverage or complementary slackness check failed")
            return Solution(p, lam, mu.copy(), evaluations, sweeps)
        if err < 0:
            lo = lam
        else:
            hi = lam
    raise ArithmeticError("mean did not converge")
