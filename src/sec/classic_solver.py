"""Easy-to-hard curriculum with a uniform distribution on a difficulty prefix."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Solution:
    p: np.ndarray
    lam: float
    mu: np.ndarray
    evaluations: int
    sweeps: int


def _prefixes(d, masks, rho):
    d = np.asarray(d, dtype=float)
    masks = np.asarray(masks, dtype=bool)
    if (d.ndim != 1 or not d.size or not np.isfinite(d).all()
            or masks.ndim != 2 or len(masks) != len(d)):
        raise ValueError("expected finite d[n] and masks[n,k]")
    if not 0 <= rho <= 1 or not masks.any(axis=0).all():
        raise ValueError("require 0 <= rho <= 1 and nonempty classes")
    order = np.argsort(d, kind="stable")
    sorted_d = d[order]
    # Never let the input order decide which of several ties can be sampled.
    ends = np.flatnonzero(np.r_[sorted_d[1:] != sorted_d[:-1], True]) + 1
    means = sorted_d.cumsum()[ends - 1] / ends
    return order, ends, means, masks.shape[1]


def _uniform(order, size, classes, evaluations):
    p = np.zeros(len(order))
    p[order[:size]] = 1. / size
    # No dual variables in a prefix curriculum. Do not infer logits from them.
    return Solution(p=p, lam=np.nan, mu=np.zeros(classes), evaluations=evaluations, sweeps=0)


def solve(d, masks, target, rho=0.5):
    """Select the legal prefix whose mean is closest to the requested target.

    The target selects the curriculum stage. Ties favor the smaller prefix.
    Class masks and rho are validated for evaluation, never used to reweight p.
    Targets above the data mean select all samples, with residual error.
    """
    order, sizes, means, classes = _prefixes(d, masks, rho)
    if not np.min(d) < target < np.max(d):
        raise ValueError("require min(d) < target < max(d)")
    err = np.abs(means - target)
    # Treat roundoff at a midpoint as an exact tie.
    i = np.flatnonzero(err <= err.min() + 8 * np.spacing(max(1., abs(target))))[0]
    return _uniform(order, sizes[i], classes, len(sizes))


def at_round(d, masks, r, rounds, frac=0.6, rho=0.5):
    """Original linear easy2hard pace, before forced inclusion of rare images."""
    if not (isinstance(r, (int, np.integer)) and isinstance(rounds, (int, np.integer))
            and 1 <= r <= rounds and 0 < frac <= 1):
        raise ValueError("require integer 1 <= r <= rounds and 0 < frac <= 1")
    order, sizes, _, classes = _prefixes(d, masks, rho)
    q = frac + (1 - frac) * (r - 1) / max(rounds - 1, 1)
    count = len(order) if r == rounds and rounds > 1 else max(1, int(len(order) * q))
    return _uniform(order, sizes[np.searchsorted(sizes, count)], classes, 1)
