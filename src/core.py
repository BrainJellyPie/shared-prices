"""Shared prices and routes: every solved transport problem bounds the transport cost of all other pairs.

A solved problem returns three things. The cost answers one pair. The price list is feasible for every pair and bounds
all costs from below. The routes form a tree on the places and carry the goods of every pair, which bounds all costs
from above. Both bounds equal the cost of the solved pair itself.
"""

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import numpy as np, numba as nb, ot, warnings

warnings.filterwarnings("ignore")
J = dict(nogil=True, cache=True, fastmath={"nsz", "arcp", "contract", "reassoc"})


# ------------------------------------------------------------------ one transport problem
def solve_pair(d, C):
    """Optimal transport between the surplus and the deficit of d = a - b under a metric cost. Goods that stay in place
    travel for free. Returns the cost, two price lists (upper and lower extension to all places) and the used routes."""
    p, q = np.where(d > 1e-15)[0], np.where(d < -1e-15)[0]
    if len(p) == 0 or len(q) == 0:
        return 0.0, np.zeros((2, len(d))), np.zeros((0, 2), int)
    x, y = d[p], -d[q]
    s = x.sum()
    c = np.ascontiguousarray(C[np.ix_(p, q)], dtype=np.float64)
    G, lg = ot.emd(x / s, y / y.sum(), c, numItermax=20_000_000, log=True)
    i, j = np.nonzero(G > 0)
    w = float((G[i, j] * c[i, j]).sum() * s)
    high = (C[:, q] - lg["v"][None]).min(1)
    low = (lg["u"][:, None] - C[p]).max(0)
    return w, np.stack([high, low]), np.c_[p[i], q[j]]


# ------------------------------------------------------------------ routes as trees
@nb.njit(**J)
def shortest_roads(C):
    """Minimum spanning tree of the places, sorted by length (Prim)."""
    m = C.shape[0]
    key = np.full(m, 1e300)
    par = np.full(m, -1)
    done = np.zeros(m, nb.boolean)
    key[0] = 0.0
    e = np.empty((m - 1, 2), np.int64)
    l = np.empty(m - 1)
    k = 0
    for _ in range(m):
        b, v = 1e301, -1
        for i in range(m):
            if not done[i] and key[i] < b:
                b, v = key[i], i
        done[v] = True
        if par[v] >= 0:
            e[k, 0] = par[v]
            e[k, 1] = v
            l[k] = key[v]
            k += 1
        for i in range(m):
            if not done[i] and C[v, i] < key[i]:
                key[i] = C[v, i]
                par[i] = v
    return e[np.argsort(l)]


@nb.njit(**J)
def _find(r, x):
    while r[x] != x:
        r[x] = r[r[x]]
        x = r[x]
    return x


@nb.njit(**J)
def route_tree(used, roads, m):
    """Keep the used routes and connect all other places by the shortest roads. Returns the visiting order from the root
    and the parent of every place."""
    r = np.arange(m)
    E = np.empty((m - 1, 2), np.int64)
    k = 0
    for S in (used, roads):
        for t in range(S.shape[0]):
            x, y = S[t, 0], S[t, 1]
            a, b = _find(r, x), _find(r, y)
            if a != b:
                r[a] = b
                E[k, 0] = x
                E[k, 1] = y
                k += 1
    deg = np.zeros(m + 1, np.int64)
    for t in range(k):
        deg[E[t, 0] + 1] += 1
        deg[E[t, 1] + 1] += 1
    ptr = np.cumsum(deg)
    pos = ptr.copy()
    adj = np.empty(2 * k, np.int64)
    for t in range(k):
        x, y = E[t, 0], E[t, 1]
        adj[pos[x]] = y
        pos[x] += 1
        adj[pos[y]] = x
        pos[y] += 1
    order = np.empty(m, np.int32)
    par = np.full(m, -1, np.int32)
    order[0] = 0
    h, n = 0, 1
    seen = np.zeros(m, nb.boolean)
    seen[0] = True
    while h < n:
        v = order[h]
        h += 1
        for t in range(ptr[v], ptr[v + 1]):
            u = adj[t]
            if not seen[u]:
                seen[u] = True
                par[u] = v
                order[n] = u
                n += 1
    return order, par


@nb.njit(**J)
def carry(d, order, par, C, head, nxt, amt, X, Y, A, partners=16):
    """Send the surplus of d to its deficit along a tree. Goods meet at the lowest common place, take the nearest of the
    waiting partners and are charged the direct distance. Writes the routes (sender X, receiver Y, amount A), returns their number.
    """
    m = len(d)
    k = 0
    for v in range(m):
        amt[v] = d[v]
        nxt[v] = -1
        head[v] = v if d[v] != 0.0 else -1
    for t in range(m - 1, 0, -1):
        v = order[t]
        p = par[v]
        h = head[v]
        while h >= 0:  # bring what is left at v to its parent
            g = nxt[h]
            while amt[h] != 0.0 and head[p] >= 0 and (amt[head[p]] > 0) != (amt[h] > 0):
                o = head[p]
                before = -1
                low = C[h, o]
                prev = o
                cur = nxt[o]
                seen = 0
                while cur >= 0 and seen < partners:
                    if C[h, cur] < low:
                        low = C[h, cur]
                        o = cur
                        before = prev
                    prev = cur
                    cur = nxt[cur]
                    seen += 1
                x = min(abs(amt[h]), abs(amt[o]))
                if amt[h] > 0:
                    X[k] = h
                    Y[k] = o
                else:
                    X[k] = o
                    Y[k] = h
                A[k] = x
                k += 1
                gone = False
                if abs(amt[h]) <= abs(amt[o]):
                    amt[o] += amt[h]
                    amt[h] = 0.0
                    gone = abs(amt[o]) < 1e-17
                else:
                    amt[h] += amt[o]
                    amt[o] = 0.0
                    gone = True
                if gone:
                    if before < 0:
                        head[p] = nxt[o]
                    else:
                        nxt[before] = nxt[o]
            if abs(amt[h]) > 1e-17:
                nxt[h] = head[p]
                head[p] = h
            h = g
    return k


# ------------------------------------------------------------------ joints of price lists
@nb.njit(**J)
def _joint(f, g, d, nz, s, o):
    """Best shift t for max(f, g + t) and min(f, g + t). Neither lets a price difference exceed the distance."""
    for a in range(nz):
        s[a] = f[a] - g[a]
    o = np.argsort(s[:nz])
    best = 0.0
    T = 0.0
    kind = 0
    gain = 0.0
    mass = 0.0
    for a in range(1, nz):
        mass += d[o[a - 1]]
        gain += mass * (s[o[a]] - s[o[a - 1]])
        if gain > best:
            best = gain
            T = s[o[a]]
            kind = 1
    gain = 0.0
    mass = 0.0
    for a in range(nz - 2, -1, -1):
        mass += d[o[a + 1]]
        gain -= mass * (s[o[a + 1]] - s[o[a]])
        if gain > best:
            best = gain
            T = s[o[a]]
            kind = 2
    return best, T, kind


# ------------------------------------------------------------------ bounds of many pairs
@nb.njit(**J)
def bound_pairs(M, F, S, orders, pars, C, I, K_, own, Q, passes, nroute, rounds, tight=1, share=0.5, partners=16):
    """Bounds of every pair (I[t], K_[t]) from the Q price lists that value it most and from the routes that belong to them.
    Columns of the result: best single price list, joined and tightened price lists, best route tree, routes after the reassignment of goods.
    own[t] is a solved problem to leave out, or -1."""
    m = M.shape[1]
    nl = F.shape[0]
    nt = len(I)
    out = np.empty((nt, 4))
    best = np.empty(Q)
    who = np.empty(Q, np.int64)
    cap = 6 * m + 16
    f, g, dz, s = np.empty(m), np.empty(m), np.empty(m), np.empty(m)
    idx, pos = np.empty(m, np.int64), np.empty(m, np.int64)
    d, e = np.empty(m), np.empty(m)
    head, nxt, amt = np.empty(m, np.int64), np.empty(m, np.int64), np.empty(m)
    o = np.empty(m, np.int64)
    tr = np.empty(Q, np.int64)
    X, Y, A = np.empty(cap, np.int64), np.empty(cap, np.int64), np.empty(cap)
    X1, Y1, A1 = np.empty(m, np.int64), np.empty(m, np.int64), np.empty(m)
    slack = np.empty(cap)
    for t in range(nt):
        i, j = I[t], K_[t]
        best[:] = -1.0
        who[:] = 0
        nz = 0
        for k in range(nl):  # price lists with the largest values
            if k // 2 == own[t]:
                continue
            v = S[k, i] - S[k, j]
            a = abs(v)
            if a > best[Q - 1]:
                q = Q - 1
                while q > 0 and best[q - 1] < a:
                    best[q] = best[q - 1]
                    who[q] = who[q - 1]
                    q -= 1
                best[q] = a
                who[q] = (k + 1) if v > 0 else -(k + 1)
        for x in range(m):
            d[x] = M[i, x] - M[j, x]
            if d[x] != 0.0:
                idx[nz] = x
                pos[x] = nz
                dz[nz] = d[x]
                nz += 1
        if nz == 0:
            out[t] = 0.0
            continue
        sg = 1.0 if who[0] > 0 else -1.0
        k = abs(who[0]) - 1
        for a in range(nz):
            f[a] = sg * F[k, idx[a]]
        for _ in range(passes):  # join the lists one after another
            tot = 0.0
            for q in range(1, Q):
                if who[q] == 0:
                    break
                sg = 1.0 if who[q] > 0 else -1.0
                k = abs(who[q]) - 1
                for a in range(nz):
                    g[a] = sg * F[k, idx[a]]
                w, T, kind = _joint(f, g, dz, nz, s, o)
                if kind == 1:
                    for a in range(nz):
                        f[a] = max(f[a], g[a] + T)
                elif kind == 2:
                    for a in range(nz):
                        f[a] = min(f[a], g[a] + T)
                tot += w
            if tot <= 1e-9 * best[0]:
                break
        for _ in range(tight):  # lowest prices that receivers can have, then highest prices of senders
            for b in range(nz):
                if dz[b] < 0:
                    v = -1e300
                    y = idx[b]
                    for a in range(nz):
                        if dz[a] > 0:
                            v = max(v, f[a] - C[y, idx[a]])
                    f[b] = v
            for a in range(nz):
                if dz[a] > 0:
                    v = 1e300
                    x = idx[a]
                    for b in range(nz):
                        if dz[b] < 0:
                            v = min(v, f[b] + C[x, idx[b]])
                    f[a] = v
        low = 0.0
        for a in range(nz):
            low += f[a] * dz[a]
        up = 1e300
        nr = 0
        nk = 0
        for q in range(Q):  # routes of the same solved problems
            if who[q] == 0 or nr == nroute:
                break
            k = (abs(who[q]) - 1) // 2
            new = True
            for r in range(nr):
                if tr[r] == k:
                    new = False
            if not new:
                continue
            tr[nr] = k
            nr += 1
            kk = carry(d, orders[k], pars[k], C, head, nxt, amt, X1, Y1, A1, partners)
            c = 0.0
            for a in range(kk):
                c += A1[a] * C[X1[a], Y1[a]]
            if c < up:
                up = c
                nk = kk
                X[:kk] = X1[:kk]
                Y[:kk] = Y1[:kk]
                A[:kk] = A1[:kk]
        out[t, 0] = best[0]
        out[t, 1] = max(low, best[0])
        out[t, 2] = up
        for r in range(
            rounds
        ):  # the prices rank the routes by their excess; goods on the half with the largest excess are matched again
            k = tr[r % nr]
            for a in range(nk):
                slack[a] = C[X[a], Y[a]] - f[pos[X[a]]] + f[pos[Y[a]]]
            c0 = min(nk - 1, int(nk * (1 - share)))
            cut = np.partition(slack[:nk], c0)[c0]
            e[:] = 0.0
            old = 0.0
            for a in range(nk):
                if slack[a] >= cut:
                    e[X[a]] += A[a]
                    e[Y[a]] -= A[a]
                    old += A[a] * C[X[a], Y[a]]
            kk = carry(e, orders[k], pars[k], C, head, nxt, amt, X1, Y1, A1, partners)
            c = 0.0
            for a in range(kk):
                c += A1[a] * C[X1[a], Y1[a]]
            if c < old * (1 - 1e-12):
                n = 0
                for a in range(nk):
                    if slack[a] < cut:
                        X[n] = X[a]
                        Y[n] = Y[a]
                        A[n] = A[a]
                        n += 1
                if n + kk > cap:
                    break
                X[n : n + kk] = X1[:kk]
                Y[n : n + kk] = Y1[:kk]
                A[n : n + kk] = A1[:kk]
                nk = n + kk
                up += c - old
        out[t, 3] = up
    return out


class Library:
    """Price lists and route trees of the solved pairs."""

    def __init__(s, M, C):
        s.M = np.ascontiguousarray(M, dtype=np.float64)
        s.C = np.ascontiguousarray(C, dtype=np.float64)
        s.roads = shortest_roads(s.C)
        s.pairs, s.w, s._F, s._o, s._p = [], [], [], [], []

    def solve(s, i, j):
        w, f, used = solve_pair(s.M[i] - s.M[j], s.C)
        o, p = route_tree(used, s.roads, s.M.shape[1])
        s.pairs.append((i, j))
        s.w.append(w)
        s._F.append(f)
        s._o.append(o)
        s._p.append(p)
        return w

    def close(s):
        s.F = np.concatenate(s._F)
        s.orders = np.array(s._o)
        s.pars = np.array(s._p)
        s.S = s.F @ s.M.T
        s.P = np.array(s.pairs)
        s.y = np.array(s.w)

    def bounds(s, I, K, own=None, Q=12, passes=2, nroute=6, rounds=12, tight=1, share=0.5, partners=16):
        """columns: best single price list, joined and tightened price lists, best route tree, reassigned routes"""
        own = np.full(len(I), -1) if own is None else own
        return bound_pairs(
            s.M,
            s.F,
            s.S,
            s.orders,
            s.pars,
            s.C,
            np.asarray(I),
            np.asarray(K),
            own,
            Q,
            passes,
            nroute,
            rounds,
            tight,
            share,
            partners,
        )


def optimal_costs(M, C):
    """Table of the optimal costs of all pairs."""
    n = len(M)
    W = np.zeros((n, n))
    for i in range(n):
        for j in range(i + 1, n):
            W[i, j] = W[j, i] = solve_pair(M[i] - M[j], C)[0]
    return W


# ------------------------------------------------------------------ position of the cost between the bounds
def _features(b):
    """Features of the bounds b. All features are zero when the two bounds are equal."""
    b = np.log(np.maximum(b, 1e-300))
    g = b[:, 3] - b[:, 1]
    s = b[:, 1] - b[:, 0]
    r = b[:, 2] - b[:, 3]
    return np.stack([g, g * g, g * s, g * r, np.minimum(s, g), np.minimum(r, g)], 1), b[:, 1], g


def learn_position(b, w, grid=np.logspace(-6, 2, 17)):
    """Ridge regression of log(w / lower) on the bounds of the solved pairs, each bounded from the other
    solved pairs. Returns the predictor and the leave-one-out errors of the logarithm."""
    X, lo, g = _features(b)
    y = np.log(w) - lo
    sd = np.sqrt((X**2).mean(0)) + 1e-12
    Z = X / sd
    n = len(y)
    prior = np.zeros(Z.shape[1])
    prior[0] = 0.5 * sd[0]  # the penalty draws the estimate toward the geometric mean
    r = y - Z @ prior
    u, s, vt = np.linalg.svd(Z, full_matrices=False)
    best = None
    for a in grid:
        k = s**2 / (s**2 + a * n)
        H = (u**2) @ k
        e = (r - u @ (k * (u.T @ r))) / np.maximum(1 - H, 1e-6)
        fit = np.clip(y - e, 0, g)
        err = np.mean(np.abs(np.expm1(fit - y)))
        if best is None or err < best[0]:
            best = (err, a, fit - y, vt.T @ ((s / (s**2 + a * n)) * (u.T @ r)) + prior)
    c = best[3] / sd
    return (lambda q: (lambda F: np.exp(F[1] + np.clip(F[0] @ c, 0, F[2])))(_features(q))), best[2]


def shared_prices(M, C, pairs, Q=12, passes=2, nroute=6, rounds=12, tight=1, learn=True, ntrain=400):
    """Table of all transport costs from the solutions of a few pairs. pairs: array of solved pairs (i, j).
    Returns the estimate, the lower and the upper bound (n x n), and the library."""
    L = Library(M, C)
    n = len(M)
    for i, j in pairs:
        L.solve(int(i), int(j))
    L.close()
    I, K = np.triu_indices(n, 1)
    b = L.bounds(I, K, None, Q, passes, nroute, rounds, tight)
    e = np.sqrt(b[:, 1] * b[:, 3])
    L.held = None
    if learn and len(pairs) >= 8:
        t = np.arange(min(len(pairs), ntrain))
        q = L.bounds(L.P[t, 0], L.P[t, 1], t, Q, passes, nroute, rounds, tight)
        ok = (q[:, 1] > 0) & (L.y[t] > 0)
        f, L.held = learn_position(q[ok], L.y[t][ok])
        e = f(b)
        L.train = q

    def table(v):
        T = np.zeros((n, n))
        T[I, K] = T[K, I] = v
        return T

    E, lo, up = table(np.clip(e, b[:, 1], b[:, 3])), table(b[:, 1]), table(b[:, 3])
    for T in (E, lo, up):
        T[L.P[:, 0], L.P[:, 1]] = T[L.P[:, 1], L.P[:, 0]] = L.y
    L.b = b
    return E, lo, up, L


def half_width(held, train, b, level=0.9):
    """Half-width of the interval of the logarithm for every row of b. The width is proportional to the width of the bounds,
    and the factor is a quantile of the leave-one-out errors of the solved pairs (train), each divided by the width of its bounds.
    """
    g = lambda q: np.maximum(np.log(q[:, 3] / q[:, 1]), 1e-9)
    return np.quantile(np.abs(held) / g(train), min(1, level * (1 + 1 / len(held))), method="higher") * g(b)


def neighbor_overlap(E, W, k=10):
    """Mean share of the k nearest neighbors that two tables have in common."""
    a, b = E + np.diag(np.full(len(E), np.inf)), W + np.diag(np.full(len(W), np.inf))
    A, B = np.argsort(a, 1)[:, :k], np.argsort(b, 1)[:, :k]
    return float(np.mean([len(set(x) & set(y)) / k for x, y in zip(A, B)]))
