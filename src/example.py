"""Cost table of 40 random distributions on 60 places from 40 solved pairs."""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from core import shared_prices, optimal_costs

rng = np.random.default_rng(0)
places = rng.random((60, 2))
C = np.linalg.norm(places[:, None] - places[None], axis=2)
M = rng.dirichlet(np.full(60, 0.3), size=40)
I, J = np.triu_indices(40, 1)
solved = rng.choice(len(I), 40, replace=False)
estimate, lower, upper, library = shared_prices(M, C, np.c_[I[solved], J[solved]])

W = optimal_costs(M, C)
rest = np.setdiff1d(np.arange(len(I)), solved)
w, e, l, u = (T[I[rest], J[rest]] for T in (W, estimate, lower, upper))
inside = (l <= w * (1 + 1e-9)) & (u >= w * (1 - 1e-9))
print(f"unsolved pairs: {len(rest)}")
print(f"mean relative error: {100 * np.mean(np.abs(e / w - 1)):.2f}%")
print(f"costs between their bounds: {inside.sum()} of {len(rest)}")
