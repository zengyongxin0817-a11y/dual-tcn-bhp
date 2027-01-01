import numpy as np
from registry import floors

from metrics import tol


def simple(r, pressure, coarse, mode):
    active = np.isin(mode, ["bhp", "orat"])
    p = np.where(active, np.maximum(floors[r], pressure), coarse)
    m = np.where(active, np.where(p > floors[r] + tol[r], "orat", "bhp"), mode)
    assert np.isfinite(p).all()
    assert np.array_equal(p[~active], coarse[~active])
    return p, m
