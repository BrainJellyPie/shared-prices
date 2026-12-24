"""Analyses beyond the benchmark.

usage: analyses.py name [name ...]     every function below writes its results to the folder results"""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import json, core, data, other_costs as general, competing_methods as methods, numpy as np, pandas as pd, numba as nb, ot
from benchmark import RESULTS, TABLES, SELECTIONS, approximate_costs, key, optimal_costs, select


def write(rows, name):
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, name + ".csv"), index=False)


def library(M, C, pairs):
    """Library of the solved pairs, and the function that estimates a cost from the bounds."""
    L = core.Library(M, C)
    for i, j in pairs:
        L.solve(i, j)
    L.close()
    f, _ = core.learn_position(L.bounds(L.P[:, 0], L.P[:, 1], np.arange(len(L.P))), L.y)
    return L, f


def costs_of(M, C, I, K):
    return np.array([core.solve_pair(M[i] - M[k], C)[0] for i, k in zip(I, K)])


def estimate(L, f, I, K):
    b = L.bounds(I, K)
    return np.clip(f(b), b[:, 1], b[:, 3]), b


def sliced_regression(M, C, X, I, K, B, w):
    """Regression on the sliced quantities. The first B pairs are solved and have the costs w."""
    F = methods.sliced_family(M, C, X, I, K, np.random.default_rng(0))
    return methods.sliced_regression(F, np.arange(B), w)[B:]


# bounds from single solved pairs, with numerical examples of their properties
def tree_lengths(order, parent, C):
    """Places in the order from the root, and the largest ratio of path length to distance in a tree."""
    m = len(C)
    O = list(order) if parent[order[0]] in (-1, order[0]) else list(order)[::-1]
    D = np.zeros((m, m))
    done = [O[0]]
    for x in O[1:]:
        D[x, done] = D[parent[x], done] + C[parent[x], x]
        D[done, x] = D[x, done]
        done.append(x)
    return O, (D[C > 0] / C[C > 0]).max()


def theory(
    names=("digits", "sketches", "shapes", "tweets", "gene perturbations", "rainfall", "earthquakes", "gestures"),
    n=40,
    k=30,
):
    rows, points = [], []
    r = np.random.default_rng(5)
    for name in names:
        M, C, W = optimal_costs(name)
        M, W = M[:n], W[:n, :n]
        I, K = np.triu_indices(n, 1)
        w = W[I, K]
        L = core.Library(M, C)
        at = r.permutation(len(I))[:k]
        for a in at:
            L.solve(I[a], K[a])
        L.close()
        price, triangle = np.empty((k, len(I))), np.empty((k, len(I)))
        common, first, second = [], [], []
        for t, a in enumerate(at):
            O, ratio = tree_lengths(L.orders[t], L.pars[t], L.C)
            parent = L.pars[t]
            i, j = I[a], K[a]
            s = L.S[2 * t : 2 * t + 2]
            price[t] = np.abs(s[:, I] - s[:, K]).max(0)
            triangle[t] = np.maximum(w[a] - np.minimum(W[i][I] + W[j][K], W[i][K] + W[j][I]), 0)
            _, f, used = core.solve_pair(M[i] - M[j], L.C)
            for _ in range(5):  # new amounts on the used routes
                x = r.exponential(size=len(used)) * (r.random(len(used)) < 0.7)
                d = np.zeros(M.shape[1])
                np.add.at(d, used[:, 0], x)
                np.add.at(d, used[:, 1], -x)
                if np.abs(d).sum() == 0:
                    continue
                v = core.solve_pair(d, L.C)[0]
                common.append((f[0] @ d / v, along_tree(d, O, parent, L.C) / v))
            for b in r.integers(0, len(I), 6):  # distance to the solved pair
                d = M[I[b]] - M[K[b]]
                e = min(core.solve_pair(d - sign * (M[i] - M[j]), L.C)[0] for sign in (1, -1))
                first.append((w[b] - price[t, b], 2 * e))
                second.append((along_tree(d, O, parent, L.C) - price[t, b], (1 + ratio) * e))
        q = np.ones(price.shape, bool)
        q[np.arange(k), at] = False
        c, b1, b2 = np.array(common), np.array(first), np.array(second)
        tol = 1e-9 * w.max()
        rows.append(
            dict(
                collection=name,
                comparisons=int(q.sum()),
                price_at_least_triangle=np.mean((price >= triangle - tol)[q]),
                price_share=(price / w)[q].mean(),
                triangle_share=(triangle / w)[q].mean(),
                common_route_cases=len(c),
                common_route_lower_error=np.abs(c[:, 0] - 1).max(),
                common_route_upper_error=np.abs(c[:, 1] - 1).max(),
                near_pair_cases=len(b1),
                first_inequality=np.mean(b1[:, 0] <= b1[:, 1] + tol),
                second_inequality=np.mean(b2[:, 0] <= b2[:, 1] + tol),
            )
        )
        z = r.permutation(np.flatnonzero(q.ravel()))[:1500]
        points += [
            dict(collection=name, triangle=x, price=y)
            for x, y in zip((triangle / w).ravel()[z], (price / w).ravel()[z])
        ]
    write(rows, "theory")
    write(points, "theory_points")


def along_tree(d, O, parent, C):
    """Cost of transport along the branches of a tree."""
    z = d.copy()
    cost = 0
    for x in O[:0:-1]:
        cost += C[parent[x], x] * abs(z[x])
        z[parent[x]] += z[x]
    return cost


# number of distributions and of solved pairs
def collection_size(
    names=("digits", "sketches", "clothing", "photo colors", "tweets", "shapes"),
    sizes=(50, 100, 200, 400, 800, 1600),
    solved=(12, 25, 50, 100, 200, 400),
    selections=4,
    further=400,
):
    rows = []
    for name in names:
        M, C, _ = data.load(name, 1600)
        X = methods.coordinates(C)
        for selection in range(selections):
            r = np.random.default_rng(40 + selection)
            order = r.permutation(len(M))
            for n in sizes:
                if n > len(M):
                    continue
                A = M[order[:n]]
                I, K = np.triu_indices(n, 1)
                q = r.permutation(len(I))
                te = q[-further:]
                w = costs_of(A, C, I[te], K[te])
                for B in solved if n in (50, 1600) else (100,):
                    at = q[:B]
                    L, f = library(A, C, np.c_[I[at], K[at]])
                    e, b = estimate(L, f, I[te], K[te])
                    error = np.abs(e / w - 1)
                    member = np.zeros(n, bool)
                    member[L.P.ravel()] = True
                    shared = member[I[te]] | member[K[te]]
                    row = dict(
                        collection=name,
                        selection=selection,
                        n=n,
                        pairs=len(I),
                        solved=B,
                        error=error.mean(),
                        lower=np.mean(b[:, 1] / w),
                        upper=np.mean(b[:, 3] / w),
                        share_with_member=shared.mean(),
                        error_with_member=error[shared].mean(),
                        error_without_member=error[~shared].mean() if (~shared).any() else np.nan,
                    )
                    if B == 100:
                        row["regression"] = np.mean(
                            np.abs(sliced_regression(A, C, X, np.r_[I[at], I[te]], np.r_[K[at], K[te]], B, L.y) / w - 1)
                        )
                    rows.append(row)
        write(rows, "collection_size")


# certified neighbors
def certify(lower, upper, w, n, k, solved=None):
    """k nearest neighbors of every distribution. The candidate with the smallest lower bound is solved until the set of the
    neighbors is certain. lower, upper, w: complete tables. solved: pairs that supply the prices. Returns the share of solved pairs.
    """
    L, U = np.minimum(lower, upper), upper.copy()
    np.fill_diagonal(L, np.inf)
    np.fill_diagonal(U, np.inf)
    known = np.zeros((n, n), bool) if solved is None else solved.copy()
    for i in range(n):
        while True:
            limit = np.partition(U[i], k - 1)[k - 1]
            c = np.flatnonzero(L[i] <= limit)
            o = c[~known[i, c]]
            if len(c) <= k or len(o) == 0:
                break
            j = o[np.argmin(L[i, o])]
            known[i, j] = known[j, i] = True
            L[i, j] = L[j, i] = U[i, j] = U[j, i] = w[i, j]
        limit = np.sort(np.where(np.arange(n) == i, np.inf, w[i]))[k - 1]
        assert (w[i, np.argsort(U[i])[:k]] <= limit * (1 + 1e-9)).all()
    return known.sum() / 2 / (n * (n - 1) / 2)


def straight_coordinates(name, C):
    """Coordinates of places on a sphere (kilometers) or on a circle (hours) with straight-line distances."""
    r = 24 / (2 * np.pi) if name == "daily load" else 6371.0
    return methods.coordinates(2 * r * np.sin(np.minimum(C / (2 * r), np.pi / 2)))


def certified_neighbors(ks=(1, 5, 10)):
    rows = []
    four = ("Mean position", "Max-sliced", "Relaxed transport", "Constrained transfers")
    for name in data.TEST:
        M, C, W = optimal_costs(name)
        n = len(M)
        I, K = np.triu_indices(n, 1)
        z = np.load(os.path.join(TABLES, f"bounds_{key(name)}.npz"))
        z2 = np.load(os.path.join(TABLES, f"dual_index_{key(name)}.npz"))
        _, A, _, _ = approximate_costs(name)
        low = dict(A)

        def table(v):
            Q = np.zeros((n, n))
            Q[I, K] = Q[K, I] = v
            return Q

        def mask(at):
            Q = np.zeros((n, n), bool)
            Q[I[at], K[at]] = Q[K[at], I[at]] = True
            return Q

        none = np.full((n, n), np.inf)
        B = {
            f"Shared prices, {label}%": (table(z[f"L{s}"]), table(z[f"U{s}"]), mask(z[f"at{s}"]))
            for s, label in ((0.002, "0.2"), (0.01, "1"), (0.05, "5"))
        }
        if name in ("rainfall", "earthquakes", "daily load"):
            Y = straight_coordinates(name, C)
            low["mean position"] = methods.cdist(M @ Y, M @ Y)[I, K]
            low["max-sliced"] = methods.sliced_family(M, C, Y, I, K, np.random.default_rng(0))["maxsw"]
        for k in four:
            B[k] = (table(low[k.lower()] * (1 - 1e-6)), none, None)
        B["All four"] = (np.maximum.reduce([B[k][0] for k in four]), none, None)
        u = np.full(len(I), np.inf)
        at = z["at0.01"]
        u[at] = W[I, K][at]
        B["Dual index, 1%"] = (table(z2["L0.01"]), table(u), mask(at))
        rows += [
            dict(collection=name, method=m, k=k, solved=certify(lower, upper, W, n, k, s))
            for m, (lower, upper, s) in B.items()
            for k in ks
        ]
    write(rows, "certified_neighbors")


# new distributions
def new_distributions(B=112, selections=3):
    rows = []
    for name in data.TEST:
        M, C, W = optimal_costs(name)
        n = len(M)
        h = n // 2
        for selection in range(selections):
            r = np.random.default_rng(90 + selection)
            p = r.permutation(n)
            a, b = p[:h], p[h:]
            i, j = np.triu_indices(h, 1)
            q = r.permutation(len(i))
            L, f = library(M, C, np.c_[a[i[q[:B]]], a[j[q[:B]]]])
            x, y = np.triu_indices(len(b), 1)
            groups = dict(
                first_half=(a[i[q[B:]]], a[j[q[B:]]]),
                across_halves=(np.repeat(a, len(b)), np.tile(b, len(a))),
                other_half=(b[x], b[y]),
            )
            rows.append(
                dict(
                    collection=name,
                    selection=selection,
                    **{k: np.mean(np.abs(estimate(L, f, u, v)[0] / W[u, v] - 1)) for k, (u, v) in groups.items()},
                )
            )
    write(rows, "new_distributions")


# powers of the distance
@nb.njit(nogil=True, cache=True, fastmath=True)
def _slices_power(M, P, order, C, I, K, power):
    npj, m = order.shape
    nt = len(I)
    out = np.empty((nt, npj, 2), np.float32)
    for t in range(nt):
        a, b = M[I[t]], M[K[t]]
        for l in range(npj):
            o = order[l]
            p = P[l]
            i = j = 0
            ra = a[o[0]]
            rb = b[o[0]]
            s1 = 0.0
            s2 = 0.0
            while True:
                while ra <= 1e-15:
                    i += 1
                    if i == m:
                        break
                    ra = a[o[i]]
                if i == m:
                    break
                while rb <= 1e-15:
                    j += 1
                    if j == m:
                        break
                    rb = b[o[j]]
                if j == m:
                    break
                w = min(ra, rb)
                x, y = o[i], o[j]
                s1 += w * abs(p[x] - p[y]) ** power
                s2 += w * C[x, y]
                ra -= w
                rb -= w
            out[t, l, 0] = s1
            out[t, l, 1] = s2
    return out


def sliced_family_power(M, X, I, K, power, c):
    """Sliced quantities for a power of the distance with the cost table c."""
    r = np.random.default_rng(0)
    U = r.standard_normal((100, X.shape[1]))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    P = U @ X.T
    Z = _slices_power(M, P, np.argsort(P, 1), c, I, K, power)
    E = methods.extreme_lines(M, c, X, U, Z, I, K, power)
    s, l = Z[..., 0].astype(float), Z[..., 1].astype(float)
    mean = l.mean()
    e = (s + 1e-6 * mean) / (s + 1e-6 * mean).sum(1, keepdims=True)
    q = -10 * l / mean
    q = np.exp(q - q.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    return dict(sw=s.mean(1), pwd=l.mean(1), ebsw=(e * s).sum(1), est=(q * l).sum(1), maxsw=E[:, 0], swgg=E[:, 1])


def powers(n=100, share=0.01):
    rows = []
    for name in data.TEST:
        M, C, _ = data.load(name)
        M = M[:n]
        C = C / C.max()
        I, K = np.triu_indices(len(M), 1)
        X = methods.coordinates(C)
        at = np.random.default_rng(3).permutation(len(I))[: int(share * len(I))]
        P = np.c_[I[at], K[at]]
        rest = np.ones(len(I), bool)
        rest[at] = False
        for label, p in (("square root", 0.5), ("distance", 1.0), ("squared", 2.0), ("cubed", 3.0)):
            c = C**p
            if p <= 1:
                W = core.optimal_costs(M, c)[I, K]
                E, lower, upper, _ = core.shared_prices(M, c, P)
                e, l, u = E[I, K], lower[I, K], upper[I, K]
            else:
                W = general.optimal_costs(M, c)
                e, b, _ = general.shared_prices(M, c, P)
                l, u = b[:, 1], b[:, 3]
            if p <= 1:  # a power up to one is again a distance and has its own coordinates
                F = methods.sliced_family(M, c, methods.coordinates(c), I, K, np.random.default_rng(0))
            else:
                F = sliced_family_power(M, X, I, K, p, c)
            q = max(p, 1.0)  # for powers above one, the costs and the quantities enter as Wasserstein distances of this order
            g = methods.sliced_regression({k: v ** (1 / q) for k, v in F.items()}, at, W[at] ** (1 / q)) ** q
            rows.append(
                dict(
                    collection=name,
                    cost=label,
                    power=p,
                    error=np.mean(np.abs(e / W - 1)[rest]),
                    regression=np.mean(np.abs(g / W - 1)[rest]),
                    lower=np.mean((l / W)[rest]),
                    upper=np.mean((u / W)[rest]),
                    violations=int((l > W * (1 + 1e-9)).sum() + (u < W * (1 - 1e-9)).sum()),
                )
            )
    write(rows, "powers")


# components and parameters
def components(share=0.01):
    rows = []
    tree, solve = core.route_tree, core.solve_pair
    for name in data.TUNING + data.TEST:
        for selection in SELECTIONS:
            M, C, W, I, K, at, rest = select(name, share, selection)
            w = W[I, K]
            y = w[at]
            P = np.c_[I[at], K[at]]
            run = lambda **k: core.shared_prices(M, C, P, **k)
            error = lambda e: np.mean(np.abs(e / w - 1)[rest])
            E, _, _, L = run()
            o = {"full method": error(E[I, K])}

            def relearn(c):
                f, _ = core.learn_position(L.train[:, c], y)
                b = L.b[:, c]
                return error(np.clip(f(b), b[:, 1], b[:, 3]))

            o["lower bound only"] = error(methods.scale(L.train[:, 1], y) * L.b[:, 1])
            o["upper bound only"] = error(methods.scale(L.train[:, 3], y) * L.b[:, 3])
            o["geometric mean"] = error(np.sqrt(L.b[:, 1] * L.b[:, 3]))
            o["no joining"] = relearn([0, 0, 2, 3])
            o["no reassignment"] = relearn([0, 1, 2, 2])
            o["no tightening"] = error(run(tight=0)[0][I, K])
            core.route_tree = lambda used, roads, m: tree(used[:0], roads, m)
            o["one common tree"] = error(run()[0][I, K])
            core.route_tree = tree
            core.solve_pair = lambda d, c: (lambda q: (q[0], np.stack([q[1][0], q[1][0]]), q[2]))(solve(d, c))
            o["one extension"] = error(run()[0][I, K])
            core.solve_pair = solve
            rows += [dict(collection=name, selection=selection, version=k, error=v) for k, v in o.items()]
    write(rows, "components")


def parameters(share=0.01, selections=2):
    """Effect of single parameters on the error and the bounds in the five tuning collections."""
    grid = (
        [("price lists", q, dict(Q=q, nroute=min(6, q))) for q in (1, 2, 4, 8, 12, 16, 24)]
        + [("rounds of joining", q, dict(passes=q)) for q in (1, 2, 4)]
        + [("rounds of tightening", q, dict(tight=q)) for q in (0, 1, 2)]
        + [("trees", q, dict(nroute=q)) for q in (1, 2, 4, 6, 12)]
    )
    grid += (
        [("rounds of reassignment", q, dict(rounds=q)) for q in (0, 3, 6, 12, 24, 48)]
        + [("share of reassigned routes", q, dict(share=q)) for q in (0.125, 0.25, 0.5, 0.75, 1.0)]
        + [("candidates", q + 1, dict(partners=q)) for q in (0, 4, 16, 64)]
    )
    rows = []
    for name in data.TUNING:
        for selection in range(selections):
            M, C, W, I, K, at, rest = select(name, share, selection)
            w = W[I, K]
            L = core.Library(M, C)
            for a in at:
                L.solve(I[a], K[a])
            L.close()
            for parameter, value, k in grid:
                b = L.bounds(I, K, **k)
                f, _ = core.learn_position(L.bounds(I[at], K[at], np.arange(len(at)), **k), L.y)
                e = np.clip(f(b), b[:, 1], b[:, 3])
                rows.append(
                    dict(
                        collection=name,
                        selection=selection,
                        parameter=parameter,
                        value=value,
                        error=np.mean(np.abs(e / w - 1)[rest]),
                        lower=np.mean((b[:, 1] / w)[rest]),
                        upper=np.mean((b[:, 3] / w)[rest]),
                    )
                )
    write(rows, "parameters")


def groups(share=0.01):
    """Error in five groups of pairs, ordered by the ratio of the bounds."""
    rows = []
    for name in data.TEST:
        for selection in SELECTIONS:
            M, C, W, I, K, at, rest = select(name, share, selection)
            w = W[I, K][rest]
            E, _, _, L = core.shared_prices(M, C, np.c_[I[at], K[at]])
            e = np.abs(E[I, K][rest] / w - 1)
            ratio = (L.b[:, 3] / L.b[:, 1])[rest]
            g = np.argsort(np.argsort(ratio)) * 5 // len(w)
            rows += [
                dict(
                    collection=name,
                    selection=selection,
                    group=k + 1,
                    error=e[g == k].mean(),
                    width=(ratio - 1)[g == k].mean(),
                )
                for k in range(5)
            ]
    write(rows, "groups")


# rainfall
def example():
    """One solved pair of the rainfall record, July and January of 2015."""
    M, P, t = data.rain(2)
    C = data.sphere(*P.T)
    i, j = np.flatnonzero(t == "2015-07")[0], np.flatnonzero(t == "2015-01")[0]
    d = M[i] - M[j]
    p, q = np.where(d > 0)[0], np.where(d < 0)[0]
    s = d[p].sum()
    G = ot.emd(d[p] / s, -d[q] / -d[q].sum(), C[np.ix_(p, q)], numItermax=20_000_000) * s
    a, b = np.nonzero(G > 0)
    w, f, _ = core.solve_pair(d, C)
    np.savez(
        os.path.join(RESULTS, "example.npz"),
        d=d,
        f=f,
        w=w,
        sender=p[a],
        receiver=q[b],
        amount=G[a, b],
        place=P,
        a=M[i],
        b=M[j],
    )


def rainfall(B=300, further=400):
    """Table of all pairs of months on the grid of 5 degrees, and the cost between every month and its climatology."""
    M, P, months = data.rain(2)
    C = data.sphere(*P.T)
    n = len(M)
    I, K = np.triu_indices(n, 1)
    q = np.random.default_rng(11).permutation(len(I))
    at, te = q[:B], q[-further:]
    month, year = (np.array([int(x[a:b]) for x in months]) for a, b in ((5, 7), (0, 4)))
    climatology = np.stack([M[(month == k) & (year >= 1991) & (year <= 2020)].mean(0) for k in range(1, 13)])
    climatology /= climatology.sum(1, keepdims=True)
    A = np.r_[M, climatology]
    L, f = library(A, C, np.c_[I[at], K[at]])
    w = costs_of(M, C, I[te], K[te])
    b = np.concatenate([L.bounds(I[a : a + 5000], K[a : a + 5000]) for a in range(0, len(I), 5000)])
    e = np.clip(f(b), b[:, 1], b[:, 3])
    D = np.zeros((n, n), np.float32)
    D[I, K] = D[K, I] = e
    D[I[at], K[at]] = D[K[at], I[at]] = L.y
    np.savez_compressed(
        os.path.join(RESULTS, "rainfall_table.npz"),
        D=D,
        lower=b[:, 1].astype(np.float32),
        upper=b[:, 3].astype(np.float32),
        test=te,
        w=w,
        months=months,
    )
    np.savez_compressed(os.path.join(RESULTS, "climatology.npz"), climatology=climatology, place=P)
    v = np.abs(e[te] / w - 1)
    json.dump(
        dict(
            months=n,
            places=M.shape[1],
            pairs=len(I),
            solved=B,
            error=float(v.mean()),
            error_km=float(np.abs(e[te] - w).mean()),
            mean_km=float(w.mean()),
            lower=float((b[te, 1] / w).mean()),
            upper=float((b[te, 3] / w).mean()),
            violations=int((b[te, 1] > w * (1 + 1e-9)).sum() + (b[te, 3] < w * (1 - 1e-9)).sum()),
        ),
        open(os.path.join(RESULTS, "rainfall.json"), "w"),
        indent=1,
    )
    lines = [
        l.split()
        for l in open(data.get("https://psl.noaa.gov/data/correlation/oni.data", "oni.data")).read().splitlines()[1:]
    ]
    oni = {
        f"{int(l[0])}-{k + 1:02d}": float(v)
        for l in lines
        if len(l) == 13
        for k, v in enumerate(l[1:])
        if float(v) > -90
    }
    J = n + month - 1
    e, b = estimate(L, f, np.arange(n), J)
    pd.DataFrame(
        dict(
            month=months,
            estimate=e,
            lower=b[:, 1],
            upper=b[:, 3],
            optimal=costs_of(A, C, np.arange(n), J),
            oni=[oni.get(k, np.nan) for k in months],
        )
    ).to_csv(os.path.join(RESULTS, "climatology_costs.csv"), index=False)


# gene perturbations
def gene_perturbations(share=0.01):
    """Table of all populations over 2,000 cell states."""
    M, C, genes, _ = data.cells(2000)
    I, K = np.triu_indices(len(M), 1)
    W = core.optimal_costs(M, C)
    w = W[I, K]
    at = np.random.default_rng(2).permutation(len(I))[: int(share * len(I))]
    E, lower, upper, _ = core.shared_prices(M, C, np.c_[I[at], K[at]])
    rest = np.ones(len(I), bool)
    rest[at] = False
    g = np.load(os.path.join(data.PREP, "norman_pca.npz"))["g"]
    np.savez_compressed(
        os.path.join(RESULTS, "gene_perturbations.npz"),
        W=W,
        E=E,
        lower=lower,
        upper=upper,
        genes=genes,
        cells=[int((g == a).sum()) for a in genes],
        solved=np.c_[I[at], K[at]],
    )
    json.dump(
        dict(
            n=len(M),
            places=M.shape[1],
            pairs=len(I),
            solved=len(at),
            error=float(np.mean(np.abs(E[I, K] / w - 1)[rest])),
            neighbors=core.neighbor_overlap(E, W),
            lower=float((lower[I, K] / w)[rest].mean()),
            upper=float((upper[I, K] / w)[rest].mean()),
        ),
        open(os.path.join(RESULTS, "gene_perturbations.json"), "w"),
        indent=1,
    )


def equal_cells(states=2000, cells=200, share=0.01):
    """The same table from equal numbers of cells, and the costs between samples of untreated cells."""
    z = np.load(os.path.join(data.PREP, "norman_pca.npz"))
    P, g = z["P"].astype(float), z["g"]
    z = np.load(os.path.join(RESULTS, "gene_perturbations.npz"))
    genes = z["genes"]
    keep = np.flatnonzero(z["cells"] >= cells)
    km = data.kmeans(P, states, n=40000)
    state = km.predict(P)
    C = data.euclid(km.cluster_centers_)
    r = np.random.default_rng(1)
    M = np.zeros((len(keep), states))
    for u, a in enumerate(keep):
        np.add.at(M[u], state[r.choice(np.flatnonzero(g == genes[a]), cells, replace=False)], 1 / cells)
    W = core.optimal_costs(M, C)
    I, K = np.triu_indices(len(M), 1)
    at = np.random.default_rng(2).permutation(len(I))[: int(share * len(I))]
    E = core.shared_prices(M, C, np.c_[I[at], K[at]])[0]
    untreated = r.permutation(np.flatnonzero(g == "control"))
    H = np.zeros((20, states))
    for u in range(20):
        np.add.at(H[u], state[untreated[u * cells : (u + 1) * cells]], 1 / cells)
    np.savez_compressed(
        os.path.join(RESULTS, "equal_cells.npz"),
        W=W,
        E=E,
        populations=keep,
        untreated=core.optimal_costs(H, C)[np.triu_indices(20, 1)],
    )


if __name__ == "__main__":
    for name in sys.argv[1:]:
        globals()[name]()
