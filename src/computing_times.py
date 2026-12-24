"""Computing times of the optimal solver and of shared prices on a single processor core.

usage: computing_times.py benchmark | large | grids     (grids reads the time of the finest grid from the results of large)
"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import time, core, data, competing_methods as methods, numpy as np, pandas as pd, ot
from benchmark import RESULTS, optimal_costs
from analyses import sliced_regression


def cost(d, C):
    """Optimal cost without prices and routes."""
    p, q = np.where(d > 1e-15)[0], np.where(d < -1e-15)[0]
    x, y = d[p], -d[q]
    s = x.sum()
    return ot.emd2(x / s, y / y.sum(), C[np.ix_(p, q)], numItermax=20_000_000) * s


def seconds(f, repeat=3):
    """Median time of repeated calls, and the value of the last call."""
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        value = f()
        times.append(time.perf_counter() - t)
    return float(np.median(times)), value


def measure(M, C, solved, further, sample):
    """Error and times of one collection with randomly selected solved pairs. The errors and the times of the bounds are means
    over the further pairs, and the time of the optimal solver is the mean over a sample of them."""
    I, K = np.triu_indices(len(M), 1)
    at, te = solved, further
    L = core.Library(M, C)
    C = L.C
    for a in at:
        L.solve(I[a], K[a])
    L.close()
    L.bounds(I[te[:2]], K[te[:2]])
    t_optimal, _ = seconds(lambda: [cost(M[I[a]] - M[K[a]], C) for a in te[:sample]], 1 if M.shape[1] > 5000 else 2)
    t_optimal /= min(sample, len(te))
    w = np.array([cost(M[I[a]] - M[K[a]], C) for a in te])
    t_bounds, b = seconds(lambda: L.bounds(I[te], K[te]))
    t_bounds /= len(te)
    t_learn, (f, _) = seconds(lambda: core.learn_position(L.bounds(I[at], K[at], np.arange(len(at))), L.y), 1)
    e = np.clip(f(b), b[:, 1], b[:, 3])
    k = min(5, len(at))
    again = core.Library(M, C)
    t_solution = seconds(lambda: [again.solve(I[a], K[a]) for a in at[:k]], 1)[0] / k
    pairs = len(I)
    return (
        dict(
            places=M.shape[1],
            n=len(M),
            pairs=pairs,
            solved=len(at),
            further=len(te),
            error=np.mean(np.abs(e / w - 1)),
            lower=np.mean(b[:, 1] / w),
            upper=np.mean(b[:, 3] / w),
            optimal_ms=1e3 * t_optimal,
            bounds_ms=1e3 * t_bounds,
            solution_ms=1e3 * t_solution,
            optimal_hours=t_optimal * pairs / 3600,
            shared_prices_hours=(t_solution * len(at) + t_learn + t_bounds * (pairs - len(at))) / 3600,
        ),
        L,
        w,
    )


def write(rows, name):
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, name + ".csv"), index=False)


def benchmark(share=0.01, further=300):
    rows = []
    for name in data.TUNING + data.TEST:
        M, C, _ = optimal_costs(name)
        q = np.random.default_rng(1000).permutation(len(M) * (len(M) - 1) // 2)
        rows.append(dict(collection=name, **measure(M, C, q[: int(round(share * len(q)))], q[-further:], 100)[0]))
    write(rows, "computing_times")


def large(B=100, further=150):
    rows = []
    for name, n in (
        ("fine rainfall", 574),
        ("large rainfall", 574),
        ("large digits", 400),
        ("large shapes", 400),
        ("large gene perturbations", 237),
        ("large news", 400),
        ("large earthquakes", 590),
    ):
        if name == "fine rainfall":
            M, P, _ = data.rain(1)
            C = data.sphere(*P.T)
        else:
            M, C, _ = data.load(name, n)
        I, K = np.triu_indices(len(M), 1)
        q = np.random.default_rng(7).permutation(len(I))
        at, te = q[:B], q[-(40 if name == "fine rainfall" else further) :]
        row, L, w = measure(M, C, at, te, 8 if name == "fine rainfall" else 40)
        if name != "fine rainfall":
            t, e = seconds(
                lambda: sliced_regression(
                    M, C, methods.coordinates(C), np.r_[I[at], I[te]], np.r_[K[at], K[te]], B, L.y
                ),
                1,
            )
            row.update(regression_error=np.mean(np.abs(e / w - 1)), regression_hours=t / (B + len(te)) * len(I) / 3600)
        rows.append(dict(collection=name, **row))
        write(rows, "large_collections")


def grids(B=40, further=20):
    """Six grids of monthly rainfall."""
    rows = []
    for f in (12, 6, 4, 3, 2):
        M, P, _ = data.rain(f)
        q = np.random.default_rng(3).permutation(len(M) * (len(M) - 1) // 2)
        rows.append(measure(M, data.sphere(*P.T), q[:B], q[-further:], further)[0])
    z = pd.read_csv(os.path.join(RESULTS, "large_collections.csv"))
    rows.append(z[z.collection == "fine rainfall"].iloc[0][list(rows[0])].to_dict())
    write(rows, "grids")


if __name__ == "__main__":
    for name in sys.argv[1:]:
        globals()[name]()
