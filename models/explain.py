"""Exact Shapley values for one prediction.

With eleven features all 2^11 coalitions can be enumerated, so no sampling or tree-specific
approximation is needed. Absent features take their values from training rows (the
interventional value function). Contributions are in log-odds and add up exactly:
base + sum(contributions) == model log-odds of the transaction.
"""
from math import factorial

import numpy as np


def shapley_values(function, x: np.ndarray, background: np.ndarray):
    """Return (base_value, contributions) for `function` evaluated at the 1-D row `x`."""
    n, rows = len(x), len(background)
    masks = (np.arange(2 ** n)[:, None] >> np.arange(n)) & 1  # which features come from x
    mixed = np.where(masks[:, None, :].astype(bool), x, background[None, :, :])
    value = np.asarray(function(mixed.reshape(-1, n))).reshape(2 ** n, rows).mean(axis=1)

    size = masks.sum(axis=1)
    weight = np.array([factorial(s) * factorial(n - s - 1) / factorial(n) for s in range(n)])
    contributions = np.empty(n)
    for i in range(n):
        without = np.flatnonzero(masks[:, i] == 0)
        contributions[i] = np.sum(weight[size[without]] * (value[without | (1 << i)] - value[without]))
    return value[0], contributions
