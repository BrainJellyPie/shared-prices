"""Contributions of the routes to the gap between the two bounds, and width of the prediction intervals."""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import core, data, numpy as np, numba as nb, pandas as pd
from core import J, carry, _joint
from benchmark import RESULTS, SELECTIONS, select


@nb.njit(**J)
def gap_pairs(M, F, S, orders, pars, C, I, K_, own, Q, passes, nroute, rounds, tight=1, share=0.5, partners=16):
    """As core.bound_pairs, with two further values for every pair: the sum of amount times excess over all routes of the best
    tree, and the same sum over the half of the routes with the largest excess."""
    m = M.shape[1]
    nl = F.shape[0]
    nt = len(I)
    out = np.empty((nt, 4))
    parts = np.zeros((nt, 2))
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
            if r == 0:
                for a in range(nk):
                    parts[t, 0] += A[a] * slack[a]
                    if slack[a] >= cut:
                        parts[t, 1] += A[a] * slack[a]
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
    return out, parts


if __name__ == "__main__":
    rows = []
    for name in data.TEST:
        for selection in SELECTIONS:
            M, C, W, I, K, at, rest = select(name, 0.01, selection)
            E, lower, upper, L = core.shared_prices(M, C, np.c_[I[at], K[at]])
            b, parts = gap_pairs(
                L.M, L.F, L.S, L.orders, L.pars, L.C, I[rest], K[rest], np.full(rest.sum(), -1), 12, 2, 6, 12
            )
            gap = b[:, 2] - b[:, 1]
            ok = gap > 1e-9 * b[:, 2]
            q = core.half_width(L.held, L.train, L.b[rest])[ok] / np.log(L.b[rest][ok, 3] / L.b[rest][ok, 1])
            rows.append(
                dict(
                    collection=name,
                    selection=selection,
                    top_half=(parts[ok, 1] / parts[ok, 0]).mean(),
                    interval_ratio=2 * np.median(q),
                )
            )
    pd.DataFrame(rows).to_csv(os.path.join(RESULTS, "gap.csv"), index=False)
