"""Benchmark of shared prices and all competing methods on 25 collections, with five shares of solved pairs and three
random selections of the solved pairs.

usage: benchmark.py [collection ...]
Writes results/benchmark_<collection>.csv, and the tables of costs and bounds to cost_tables."""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, data, competing_methods as methods, numpy as np, pandas as pd

RESULTS = os.path.join(data.ROOT, "results")
TABLES = os.path.join(data.ROOT, "cost_tables")
os.makedirs(RESULTS, exist_ok=True)
os.makedirs(TABLES, exist_ok=True)
SHARES, SELECTIONS = (0.002, 0.005, 0.01, 0.02, 0.05), (0, 1, 2)


def key(name):
    return name.replace(" ", "_")


def optimal_costs(name, n=150):
    """Distributions, distances and the table of optimal costs of a collection."""
    path = os.path.join(TABLES, f"optimal_costs_{key(name)}.npz")
    M, C, _ = data.load(name, n)
    if not os.path.exists(path):
        np.savez(path, W=core.optimal_costs(M, C))
    return M, C, np.load(path)["W"]


def approximate_costs(name):
    """Approximate costs of all pairs from the methods that need no solved pair, the sliced quantities and the Sinkhorn costs."""
    path = os.path.join(TABLES, f"approximate_costs_{key(name)}.npz")
    M, C, _ = optimal_costs(name)
    if not os.path.exists(path):
        A, F, _ = methods.approximate_costs(M, C)
        A["Meta OT"] = methods.meta_ot(M, C)
        S = methods.sinkhorn_costs(M, C)
        np.savez(path, S=S, **{"A|" + k: v for k, v in A.items()}, **{"F|" + k: v for k, v in F.items()})
    z = np.load(path)
    part = lambda c: {k[2:]: z[k] for k in z.files if k[:2] == c + "|"}
    return methods.coordinates(C), part("A"), part("F"), z["S"]


def select(name, share, selection):
    """Distributions, distances, optimal costs, all pairs, the solved pairs and a mask of the unsolved pairs."""
    M, C, W = optimal_costs(name)
    I, K = np.triu_indices(len(M), 1)
    B = max(10, int(round(share * len(I))))
    at = np.random.default_rng(1000 + selection).permutation(len(I))[:B]
    rest = np.ones(len(I), bool)
    rest[at] = False
    return M, C, W, I, K, at, rest


def accuracy(estimate, W, I, K, at, rest):
    """Mean relative error over the unsolved pairs, and overlap of the 10 nearest neighbors."""
    w = W[I, K]
    e = np.abs(estimate / w - 1)[rest]
    G = np.zeros_like(W)
    G[I, K] = G[K, I] = estimate
    G[I[at], K[at]] = G[K[at], I[at]] = w[at]
    return dict(error=e.mean(), median=np.median(e), p95=np.quantile(e, 0.95), neighbors=core.neighbor_overlap(G, W))


def near_neighbors(W, k=10):
    """Pairs in which one distribution belongs to the k nearest neighbors of the other."""
    n = len(W)
    order = np.argsort(W + np.diag(np.full(n, np.inf)), 1)[:, :k]
    near = np.zeros((n, n), bool)
    np.put_along_axis(near, order, True, 1)
    return near | near.T


def evaluate_shared_prices(M, C, W, I, K, at, rest):
    """Error, bounds and coverage of shared prices, and the tables of the estimate and both bounds."""
    w = W[I, K]
    E, lower, upper, L = core.shared_prices(M, C, np.c_[I[at], K[at]])
    l, u = lower[I, K] / w, upper[I, K] / w
    train = L.train[(L.train[:, 1] > 0) & (L.y[: len(L.train)] > 0)]
    h = core.half_width(L.held, train, L.b)
    inside = np.abs(np.log(E[I, K] / w)) <= h + 1e-12
    near = near_neighbors(W)[I, K] & rest
    group = np.argsort(np.argsort(L.b[rest, 3] / L.b[rest, 1])) * 5 // rest.sum()
    row = dict(
        accuracy(E[I, K], W, I, K, at, rest),
        lower=l[rest].mean(),
        upper=u[rest].mean(),
        single=(L.b[:, 0] / w)[rest].mean(),
        tree=(L.b[:, 2] / w)[rest].mean(),
        violations=int((l[rest] > 1 + 1e-9).sum() + (u[rest] < 1 - 1e-9).sum()),
        unsolved=int(rest.sum()),
        covered=inside[rest].mean(),
        covered_near=inside[near].mean(),
        halfwidth=np.median(h[rest]),
        within1=np.mean((u / l)[rest] <= 1.01),
        within5=np.mean((u / l)[rest] <= 1.05),
        within10=np.mean((u / l)[rest] <= 1.1),
        **{f"covered_group{q + 1}": inside[rest][group == q].mean() for q in range(5)},
    )
    return row, E[I, K], lower[I, K], upper[I, K]


def evaluate_dual_index(values, W, I, K, at):
    """Largest value over the price lists of all solved pairs, and the same value multiplied by a factor. values holds the
    values of both price lists of every solved pair for all distributions."""
    B, w = len(at), W[I, K]
    Z = values[:B].reshape(2 * B, len(W))
    bound = np.zeros(len(I))
    for a in range(0, 2 * B, 64):
        bound = np.maximum(bound, np.abs(Z[a : a + 64][:, I] - Z[a : a + 64][:, K]).max(0))
    own = np.empty(B)  # value of a solved pair from the price lists of the other solved pairs
    for k in range(B):
        q = np.abs(Z[:, I[at[k]]] - Z[:, K[at[k]]])
        q[2 * k : 2 * k + 2] = 0
        own[k] = q.max()
    return methods.scale(own, w[at]) * bound, bound


def combined_regression(A, F, w, at):
    """Ridge regression of the logarithm of the cost on the logarithms of 15 approximate costs."""
    use = {k: v for k, v in A.items() if k not in ("sliced", "max-sliced")}
    use.update({k: F[k] for k in ("sw", "ebsw", "maxsw", "pwd", "est", "swgg")})
    Z = np.stack([np.log(np.maximum(v.astype(float), 1e-6 * v.mean())) for v in use.values()], 1)
    return np.exp(methods.ridge(Z[at], np.log(w[at]))(Z))


def run(name):
    M, C, W = optimal_costs(name)
    n = len(M)
    I, K = np.triu_indices(n, 1)
    w = W[I, K]
    X, A, F, S = approximate_costs(name)
    path = os.path.join(TABLES, f"wormhole_{key(name)}.npy")
    D = np.load(path) if os.path.exists(path) else None  # distances of the Wormhole embedding, from wormhole.py
    rows, bounds, dual = [], dict(w=w), {}
    for selection in SELECTIONS:
        most = select(name, max(SHARES), selection)[5]
        values = np.stack([core.solve_pair(M[I[a]] - M[K[a]], C)[1] @ M.T for a in most])
        for share in SHARES:
            *_, at, rest = select(name, share, selection)
            P = np.c_[I[at], K[at]]
            row, estimate, lower, upper = evaluate_shared_prices(M, C, W, I, K, at, rest)
            results = {"Shared prices": row}
            Q = methods.fitted_costs(M, C, X, A, F, P, w[at], selection, lambda i: W[i])
            Q["dual index"], bound = evaluate_dual_index(values, W, I, K, at)
            Q["combined regression"] = combined_regression(A, F, w, at)
            Q["Sinkhorn"] = methods.scale(S[at].astype(float), w[at]) * S
            if D is not None:  # squared or plain distances, whichever fit the solved pairs better
                error = lambda v: np.mean(np.abs(v[at] / w[at] - 1))
                Q["Wasserstein Wormhole"] = min((methods.scale(q[at], w[at]) * q for q in (D**2, D)), key=error)
            for method, v in Q.items():
                results[method] = accuracy(np.maximum(v, 0), W, I, K, at, rest)
            head = dict(collection=name, places=M.shape[1], n=n, share=share, solved=len(at), selection=selection)
            rows += [dict(head, method=method, **r) for method, r in results.items()]
            if selection == 0:
                bound[at] = w[at]
                dual[f"L{share}"] = bound
                bounds.update({f"E{share}": estimate, f"L{share}": lower, f"U{share}": upper, f"at{share}": at})
                bounds[f"regression{share}"] = Q["sliced regression"]
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, f"benchmark_{key(name)}.csv"), index=False)
    np.savez_compressed(os.path.join(TABLES, f"bounds_{key(name)}.npz"), **bounds)
    np.savez_compressed(os.path.join(TABLES, f"dual_index_{key(name)}.npz"), **dual)


if __name__ == "__main__":
    for name in sys.argv[1:] or data.TUNING + data.TEST:
        run(name)
