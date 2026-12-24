"""Shared prices for costs that violate the triangle inequality, such as the squared distance. Every place is split into
a sending and a receiving copy. A solved problem gives prices f for senders and g for receivers with f(x) + g(y) <= c(x, y)
and routes from senders to receivers, and both are used for all other pairs in the same way as for a distance."""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, numpy as np, numba as nb, ot
from core import _joint, carry, route_tree, shortest_roads, J, learn_position


def solve_pair(a, b, C):
    """Cost, prices of both extensions and used routes of one pair."""
    p, q = np.where(a > 0)[0], np.where(b > 0)[0]
    c = np.ascontiguousarray(C[np.ix_(p, q)])
    G, lg = ot.emd(a[p] / a[p].sum(), b[q] / b[q].sum(), c, numItermax=20_000_000, log=True)
    i, j = np.nonzero(G > 0)
    w = float((G[i, j] * c[i, j]).sum())
    f1 = (C[:, q] - lg["v"][None]).min(1)
    g1 = (C - f1[:, None]).min(0)
    g2 = (C[p] - lg["u"][:, None]).min(0)
    f2 = (C - g2[None]).min(1)
    return w, ((f1, g1), (f2, g2)), np.c_[p[i], len(a) + q[j]]


@nb.njit(**J)
def bound_pairs(M2, F, S, orders, pars, C2, I, K_, own, per, Q, passes, nroute, rounds):
    m = M2.shape[1]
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
        best[:] = -1e300
        who[:] = 0
        nz = 0
        for k in range(nl):
            if k // per == own[t]:
                continue
            a = S[k, i] - S[k, j]
            if a > best[Q - 1]:
                q = Q - 1
                while q > 0 and best[q - 1] < a:
                    best[q] = best[q - 1]
                    who[q] = who[q - 1]
                    q -= 1
                best[q] = a
                who[q] = k + 1
        for x in range(m):
            d[x] = M2[i, x] - M2[j, x]
            if d[x] != 0.0:
                idx[nz] = x
                pos[x] = nz
                dz[nz] = d[x]
                nz += 1
        for a in range(nz):
            f[a] = F[who[0] - 1, idx[a]]
        for _ in range(passes):
            tot = 0.0
            for q in range(1, Q):
                if who[q] == 0:
                    break
                for a in range(nz):
                    g[a] = F[who[q] - 1, idx[a]]
                w, T, kind = _joint(f, g, dz, nz, s, o)
                if kind == 1:
                    for a in range(nz):
                        f[a] = max(f[a], g[a] + T)
                elif kind == 2:
                    for a in range(nz):
                        f[a] = min(f[a], g[a] + T)
                tot += w
            if tot <= 1e-9 * abs(best[0]):
                break
        for b in range(nz):  # tighten the joined prices, as for a distance
            if dz[b] < 0:
                v = -1e300
                y = idx[b]
                for a in range(nz):
                    if dz[a] > 0:
                        v = max(v, f[a] - C2[y, idx[a]])
                f[b] = v
        for a in range(nz):
            if dz[a] > 0:
                v = 1e300
                x = idx[a]
                for b in range(nz):
                    if dz[b] < 0:
                        v = min(v, f[b] + C2[x, idx[b]])
                f[a] = v
        low = 0.0
        for a in range(nz):
            low += f[a] * dz[a]
        up = 1e300
        nr = 0
        nk = 0
        for q in range(Q):
            if who[q] == 0 or nr == nroute:
                break
            k = (who[q] - 1) // per
            new = True
            for r in range(nr):
                if tr[r] == k:
                    new = False
            if not new:
                continue
            tr[nr] = k
            nr += 1
            kk = carry(d, orders[k], pars[k], C2, head, nxt, amt, X1, Y1, A1)
            c = 0.0
            for a in range(kk):
                c += A1[a] * C2[X1[a], Y1[a]]
            if c < up:
                up = c
                nk = kk
                X[:kk] = X1[:kk]
                Y[:kk] = Y1[:kk]
                A[:kk] = A1[:kk]
        out[t, 0] = max(best[0], 0.0)
        out[t, 1] = max(low, best[0], 0.0)
        out[t, 2] = up
        for r in range(rounds):
            k = tr[r % nr]
            for a in range(nk):
                slack[a] = C2[X[a], Y[a]] - f[pos[X[a]]] + f[pos[Y[a]]]
            cut = np.partition(slack[:nk], nk // 2)[nk // 2]
            e[:] = 0.0
            old = 0.0
            for a in range(nk):
                if slack[a] >= cut:
                    e[X[a]] += A[a]
                    e[Y[a]] -= A[a]
                    old += A[a] * C2[X[a], Y[a]]
            kk = carry(e, orders[k], pars[k], C2, head, nxt, amt, X1, Y1, A1)
            c = 0.0
            for a in range(kk):
                c += A1[a] * C2[X1[a], Y1[a]]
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


def shared_prices(M, C, pairs, Q=12, passes=2, nroute=6, rounds=12, ntrain=400):
    """As core.shared_prices, for any symmetric nonnegative cost with zero diagonal. Returns estimate, bounds, optimal costs of the solved pairs."""
    n, m = M.shape
    C2 = np.block([[C, C], [C, C]])
    M2 = np.zeros((2 * n, 2 * m))
    M2[:n, :m] = M
    M2[n:, m:] = M
    x = np.arange(m)
    roads = np.concatenate([np.c_[x, m + x], shortest_roads(np.ascontiguousarray(C))])
    F, o_, p_, y = [], [], [], []
    for i, j in pairs:
        w, fg, used = solve_pair(M[i], M[j], C)
        y.append(w)
        for f, g in fg:
            F += [np.r_[f, -g], np.r_[g, -f]]
        a, b = route_tree(used, roads, 2 * m)
        o_.append(a)
        p_.append(b)
    F, o_, p_, y = np.array(F), np.array(o_), np.array(p_), np.array(y)
    S = F @ M2.T
    I, K = np.triu_indices(n, 1)
    P = np.asarray(pairs)
    b = bound_pairs(M2, F, S, o_, p_, C2, I, n + K, np.full(len(I), -1), 4, Q, passes, nroute, rounds)
    t = np.arange(min(len(P), ntrain))
    q = bound_pairs(M2, F, S, o_, p_, C2, P[t, 0], n + P[t, 1], t, 4, Q, passes, nroute, rounds)
    ok = (q[:, 1] > 1e-6 * y[t]) & (y[t] > 0)
    b[:, 1] = np.maximum(b[:, 1], 1e-6 * b[:, 3])
    f, held = learn_position(q[ok], y[t][ok])
    return np.clip(f(b), b[:, 1], b[:, 3]), b, y


def optimal_costs(M, C):
    """Optimal costs of all pairs (upper triangle)."""
    n = len(M)
    I, K = np.triu_indices(n, 1)
    return np.array([solve_pair(M[i], M[k], C)[0] for i, k in zip(I, K)])
