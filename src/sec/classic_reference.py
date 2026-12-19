"""NumPy maximum-entropy reference for the paired curriculum examples."""
import numpy as np

if __package__:
    from .classic_solver import Solution
else:
    from classic_solver import Solution


def _project(logits, groups, floors, mu):
    """At fixed difficulty multiplier, optimize one class log-odds at a time."""
    for j, ix in groups:
        logits[ix] += mu[j]
    weights = np.exp(logits - np.max(logits))
    total = weights.sum()
    if not groups:
        return weights / total, 0
    for step in range(1, 201):
        change = 0.
        for j, ix in groups:
            mass = weights[ix].sum()
            if not 0 < mass < total:
                raise ArithmeticError("saturated class weights, check target feasibility")
            # Multiplying this class by exp(delta) adds delta to its log-odds.
            odds_ratio = floors[j] * (total - mass) / ((1 - floors[j]) * mass)
            delta = max(-mu[j], np.log(odds_ratio))
            if delta:
                mu[j] += delta
                weights[ix] *= np.exp(delta)
                total += mass * np.expm1(delta)
                change = max(change, abs(delta))
        if change < 1e-10:
            return weights / weights.sum(), step
    raise ArithmeticError("class update limit exceeded")


def solve(d, masks, target, rho=0.5):
    """Compute an interior entropy solution, subject to image exposure floors."""
    d = np.asarray(d, dtype=float)
    masks = np.asarray(masks, dtype=bool)
    if (d.ndim != 1 or not d.size or not np.isfinite(d).all() or masks.ndim != 2
            or len(masks) != len(d) or not masks.any(axis=0).all()):
        raise ValueError("expected finite d[n] and masks[n,k] with nonempty classes")
    if not (d.min() < target < d.max() and 0 <= rho <= 1):
        raise ValueError("require an interior target and 0 <= rho <= 1")
    freq = masks.mean(axis=0)
    floors = rho * freq
    groups = [(j, np.flatnonzero(masks[:, j])) for j in range(len(freq))
              if floors[j] > 0 and freq[j] < 1]
    mu = np.zeros_like(freq)
    sweeps = 0
    # The projected mean increases with lambda. Bracket it starting at uniform.
    direction = 1 if target >= d.mean() else -1
    for i in range(16):
        limit = direction * 2.**i
        p, count = _project(limit * d, groups, floors, np.zeros_like(mu))
        sweeps += count
        if direction * (np.sum(p * d) - target) >= 0:
            break
    else:
        raise ValueError("target could not be bracketed")
    lower, upper = sorted([0., limit])
    for iteration in range(80):
        lam = (lower + upper) / 2
        p, count = _project(lam * d, groups, floors, mu)
        sweeps += count
        residual = np.sum(p * d) - target
        if abs(residual) <= 1e-10:
            slack = np.array([p[mask].sum() for mask in masks.T]) - floors
            if (slack < -1e-8 * freq).any() or (np.abs(mu * slack) > 1e-9).any():
                raise ArithmeticError("class feasibility or complementary slackness failed")
            return Solution(p, lam, mu, i + iteration + 2, sweeps)
        if residual < 0:
            lower = lam
        else:
            upper = lam
    raise ArithmeticError("target difficulty did not converge")
