"""Competing methods. Every method uses the optimal costs of the same solved pairs, and the methods without learned weights
are multiplied by the factor that minimizes their mean relative error on these pairs.

Published software: Flowtree and Quadtree (ilyaraz/ot_estimators), tree-Wasserstein distance (oist/treeOT), Diffusion EMD
(KrishnaswamyLab/DiffusionEMD) and Wasserstein Wormhole (wormhole.py). The other methods follow their papers."""

import os, sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import contextlib, io, warnings
import core  # limits the number of threads to one
import numpy as np, numba as nb, ot
from scipy.spatial.distance import cdist

warnings.filterwarnings("ignore")
PUBLISHED = os.environ.get(
    "PUBLISHED_CODE", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "published_code")
)
J = dict(nogil=True, cache=True, fastmath=True)
SLICED = ("sw", "ebsw", "maxsw", "pwd", "est", "swgg")


@contextlib.contextmanager
def _quiet():
    """Suppresses the output of compiled libraries."""
    sys.stdout.flush()
    keep = os.dup(1), os.dup(2)
    z = os.open(os.devnull, os.O_WRONLY)
    os.dup2(z, 1)
    os.dup2(z, 2)
    try:
        yield
    finally:
        sys.stdout.flush()
        os.dup2(keep[0], 1)
        os.dup2(keep[1], 2)
        [os.close(x) for x in (*keep, z)]


def coordinates(C):
    """Coordinates from classical multidimensional scaling of the distances C."""
    m = len(C)
    H = np.eye(m) - 1 / m
    w, V = np.linalg.eigh(-0.5 * H @ C**2 @ H)
    q = w > 1e-9 * w.max()
    X = V[:, q] * np.sqrt(w[q])
    return X[:, np.argsort(-w[q])]


# projections
@nb.njit(**J)
def _slices(M, P, order, C, I, K):
    """One-dimensional cost (column 0) and cost of the lifted plan in the full space (column 1), pair x projection."""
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
                s1 += w * abs(p[x] - p[y])
                s2 += w * C[x, y]
                ra -= w
                rb -= w
            out[t, l, 0] = s1
            out[t, l, 1] = s2
    return out


@nb.njit(**J)
def _line(t, X, x0, y0, a, b, C, power, g):
    """Cost along the line t (power of the distance), cost of the same plan between the original places, and gradient g of the
    first cost. x0 and y0 are the occupied places of the distributions a and b."""
    p = X @ t
    o1, o2 = x0[np.argsort(p[x0])], y0[np.argsort(p[y0])]
    g[:] = 0
    i = j = 0
    ra, rb = a[o1[0]], b[o2[0]]
    s1 = s2 = 0.0
    while True:
        w = min(ra, rb)
        x, y = o1[i], o2[j]
        q = p[x] - p[y]
        s1 += w * abs(q) ** power
        s2 += w * C[x, y]
        e = w * power * max(abs(q), 1e-9) ** (power - 1)
        if q < 0:
            e = -e
        for k in range(len(g)):
            g[k] += e * (X[x, k] - X[y, k])
        ra -= w
        rb -= w
        if ra <= 1e-15:
            i += 1
            if i == len(o1):
                break
            ra = a[o1[i]]
        if rb <= 1e-15:
            j += 1
            if j == len(o2):
                break
            rb = b[o2[j]]
    return s1, s2


@nb.njit(**J)
def _extreme_lines(M, X, C, U, first, second, I, K, power=1.0, steps=40):
    """Largest cost along a line (column 0) and smallest cost of a plan from a line (column 1), searched over all directions.
    The search starts from the best of the lines U (rows first and second), from the line through both mean positions and
    from the first three axes. It follows the gradient for the largest cost, and random changes of decreasing size for the
    smallest cost."""
    np.random.seed(0)
    d = X.shape[1]
    out = np.empty((len(I), 2))
    g, h = np.empty(d), np.empty(d)
    starts = np.zeros((6, d))
    for t in range(len(I)):
        a, b = M[I[t]], M[K[t]]
        x0, y0 = np.flatnonzero(a > 0), np.flatnonzero(b > 0)
        starts[:] = 0
        starts[0] = U[first[t]]
        starts[1] = U[second[t]]
        for x in x0:
            starts[2] += a[x] * X[x]
        for y in y0:
            starts[2] -= b[y] * X[y]
        n = np.sqrt((starts[2] ** 2).sum())
        starts[2] = starts[2] / n if n > 0 else starts[0]
        for k in range(min(3, d)):
            starts[3 + k, k] = 1.0
        high, low = -1.0, 1e300
        u, v = starts[0].copy(), starts[0].copy()
        for k in range(3 + min(3, d)):
            s1, s2 = _line(starts[k], X, x0, y0, a, b, C, power, g)
            if s1 > high:
                high = s1
                u = starts[k].copy()
            if s2 < low:
                low = s2
                v = starts[k].copy()
        for k in (0, 2):  # largest cost, from the best random line and from the line through the means
            q = starts[k].copy()
            best = _line(q, X, x0, y0, a, b, C, power, g)[0]
            for _ in range(steps):
                n = np.sqrt((g**2).sum())
                if n == 0:
                    break
                better = False
                for mix in (0.0, 1.0):
                    z = mix * q + g / n
                    z = z / np.sqrt((z**2).sum())
                    s1, s2 = _line(z, X, x0, y0, a, b, C, power, h)
                    if s2 < low:
                        low = s2
                        v = z.copy()
                    if s1 > best * (1 + 1e-7):
                        best = s1
                        q = z.copy()
                        g[:] = h
                        better = True
                        break
                if not better:
                    break
            high = max(high, best)
        size = 0.7
        for _ in range(steps):  # smallest cost of a plan
            z = np.random.standard_normal(d)
            z = v + size * z / np.sqrt((z**2).sum())
            z = z / np.sqrt((z**2).sum())
            s1, s2 = _line(z, X, x0, y0, a, b, C, power, h)
            high = max(high, s1)
            if s2 < low:
                low = s2
                v = z.copy()
            size *= 0.9
        out[t, 0] = high
        out[t, 1] = low
    return out


def sliced_family(M, C, X, I, K, r, npj=100):
    """Six sliced quantities: the mean cost along random lines (sw), the mean with weights that emphasize large costs (ebsw) and
    the largest cost over all directions (maxsw), and the same for the plans between the original places, with the mean (pwd),
    the mean with weights that emphasize small costs (est) and the smallest cost over all directions (swgg)."""
    U = r.standard_normal((npj, X.shape[1]))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    P = U @ X.T
    Z = _slices(M, P, np.argsort(P, 1), C, I, K)
    E = extreme_lines(M, C, X, U, Z, I, K)
    s, l = Z[..., 0].astype(float), Z[..., 1].astype(float)
    sc = l.mean()
    e = (s + 1e-6 * sc) / (s + 1e-6 * sc).sum(1, keepdims=True)
    q = -10 * l / sc
    q = np.exp(q - q.max(1, keepdims=True))
    q /= q.sum(1, keepdims=True)
    return dict(sw=s.mean(1), pwd=l.mean(1), ebsw=(e * s).sum(1), est=(q * l).sum(1), maxsw=E[:, 0], swgg=E[:, 1])


def extreme_lines(M, C, X, U, Z, I, K, power=1.0):
    """Largest and smallest cost over all directions from the costs Z along the lines U."""
    A = [np.ascontiguousarray(v, float) for v in (M, X, C, U)]
    return _extreme_lines(*A, Z[..., 0].argmax(1), Z[..., 1].argmin(1), I, K, power)


# relaxations
@nb.njit(**J)
def _relax(M, C, near, I, K):
    """Nearest receiver (column 0) and nearest receivers with limited capacity (column 1), larger of both directions."""
    m = M.shape[1]
    out = np.zeros((len(I), 2))
    for t in range(len(I)):
        for s in range(2):
            a, b = (M[I[t]], M[K[t]]) if s == 0 else (M[K[t]], M[I[t]])
            r0 = r1 = 0.0
            for x in range(m):
                rem = a[x]
                if rem <= 0:
                    continue
                first = True
                for k in range(m):
                    y = near[x, k]
                    if b[y] <= 0:
                        continue
                    if first:
                        r0 += a[x] * C[x, y]
                        first = False
                    w = min(rem, b[y])
                    r1 += w * C[x, y]
                    rem -= w
                    if rem <= 1e-15:
                        break
            out[t, 0] = max(out[t, 0], r0)
            out[t, 1] = max(out[t, 1], r1)
    return out


# methods without solved pairs
def linear_transport(M, C, X):
    """Distances between the linear embeddings of the distributions, with the mean distribution as reference."""
    n = len(M)
    ref = M.mean(0)
    a = np.where(ref > 0)[0]
    Y = X[:, :40]
    Z = np.empty((n, len(a) * Y.shape[1]), np.float32)
    for i in range(n):
        b = np.where(M[i] > 0)[0]
        G = ot.emd(
            ref[a] / ref[a].sum(),
            M[i, b] / M[i, b].sum(),
            np.ascontiguousarray(C[np.ix_(a, b)] ** 2),
            numItermax=2_000_000,
        )
        Z[i] = (np.sqrt(ref[a])[:, None] * (G @ Y[b] / ref[a][:, None])).ravel()
    return cdist(Z, Z)


def approximate_costs(M, C, seed=0):
    """Approximate costs of all pairs (upper triangle), the six sliced quantities and the coordinates of the places."""
    I, K = np.triu_indices(len(M), 1)
    X = coordinates(C)
    F = sliced_family(M, C, X, I, K, np.random.default_rng(seed))
    R = _relax(M, C, np.argsort(C, 1), I, K)
    A = {
        "mean position": cdist(M @ X, M @ X)[I, K],
        "sliced": F["sw"],
        "max-sliced": F["maxsw"],
        "relaxed transport": R[:, 0],
        "constrained transfers": R[:, 1],
    }
    A["linear transport"] = linear_transport(M, C, X)[I, K]
    A["quadtree"] = _ot_estimators(M, X, "quadtree")[I, K]
    A["Flowtree"] = _ot_estimators(M, X, "flowtree")[I, K]
    A["tree-Wasserstein"] = _treeot(M, X, C)[I, K]
    A["Diffusion EMD"] = _diffusion(M, C)[I, K]
    return A, F, X


def _ot_estimators(M, X, which):
    """Quadtree or Flowtree (published software)."""
    sys.path.insert(0, os.path.join(PUBLISHED, "ot_estimators", "python"))
    import ot_estimators as ote

    n = len(M)
    V = np.ascontiguousarray(X, np.float32)
    s = ote.OTEstimators()
    s.load_vocabulary(V)
    rows = [[(int(k), float(M[i, k])) for k in np.where(M[i] > 0)[0]] for i in range(n)]
    s.load_dataset(rows)
    D = np.zeros((n, n))
    f = getattr(s, which + "_rank")
    ids = np.arange(n, dtype=np.int32)
    for i in range(n):
        o, v = np.zeros(n, np.int32), np.zeros(n, np.float32)
        f(rows[i], ids, o, v, False)
        D[i, o] = v
    return (D + D.T) / 2


def _treeot(M, X, C, lam=1e-4, nmax=20000):
    """Cluster trees with learned edge weights, mean over three trees (published software)."""
    sys.path.insert(0, os.path.join(PUBLISHED, "treeOT"))
    import treeOT as TO

    with _quiet():
        T = TO.treeOT(
            np.ascontiguousarray(X[:, :100] / C.max(), np.float32),
            method="cluster",
            cluster_type="kmeans",
            lam=lam,
            nmax=nmax,
            n_slice=3,
            is_sparse=False,
            is_leaf=True,
        )
    E = np.asarray((T.wB @ M.T).todense() if hasattr(T.wB @ M.T, "todense") else T.wB @ M.T).T
    return cdist(E, E, "cityblock")


def _diffusion(M, C, k=10, max_scale=6, n_scales=10, alpha=0.5):
    """Diffusion earth mover's distance (published software)."""
    sys.path.insert(0, os.path.join(PUBLISHED, "DiffusionEMD"))
    from DiffusionEMD import DiffusionCheb
    import scipy.sparse as sp

    m = len(C)
    s = np.sort(C, 1)[:, min(k, m - 1)] + 1e-12
    A = np.exp(-(C**2) / np.outer(s, s))
    A[A < 1e-4] = 0
    A = sp.csr_matrix((A + A.T) / 2)
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        E = DiffusionCheb(max_scale=max_scale, n_scales=n_scales, alpha=alpha).fit_transform(A, M.T.copy())
    return cdist(E, E, "cityblock")


# methods that use the solved pairs
def scale(D, w):
    """Factor c that minimizes the mean of |c D / w - 1|."""
    q = (D / w)[D > 1e-12 * w]
    if len(q) == 0:
        return 1.0
    o = np.argsort(1 / q)
    c = np.cumsum(q[o])
    return (1 / q[o])[np.searchsorted(c, c[-1] / 2)]


def least_squares(Z, w):
    """Weights of the columns of Z that minimize the squared error of the costs w, without an intercept."""
    size = Z.mean(0)
    return np.linalg.lstsq(Z / size, w, rcond=None)[0] / size


def sliced_regression(F, at, w):
    """Linear regression on the six sliced quantities (Nguyen and others 2026, model with all quantities and free weights)."""
    Z = np.stack([F[k] for k in SLICED], 1).astype(float)
    return np.maximum(Z @ least_squares(Z[at], w), 0)


def supervised_tree(M, C, I, K, at, w):
    """Weights of the branches of a cluster tree, fitted to the solved pairs by ridge regression."""
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    n, m = M.shape
    Z = linkage(squareform(C, checks=False), "average")
    E = np.zeros((n, 2 * m - 1))
    E[:, :m] = M
    h = np.zeros(2 * m - 1)
    h[m:] = Z[:, 2]
    up = np.zeros(2 * m - 1)
    for k in range(len(Z)):
        a, b = int(Z[k, 0]), int(Z[k, 1])
        E[:, m + k] = E[:, a] + E[:, b]
        up[a] = h[m + k] - h[a]
        up[b] = h[m + k] - h[b]
    base = np.abs(E[I] - E[K]) * up[None]
    keep = np.argsort(-base.mean(0))[:400]
    rest = base.sum(1) - base[:, keep].sum(1)
    Q = np.c_[base[:, keep], rest]
    A = Q[at] / w[:, None]
    c = scale(Q.sum(1)[at], w)
    best = 1e-1
    if len(w) >= 12:
        valid = np.arange(len(w)) % 4 == 0
        error = lambda a: np.mean(np.abs(A[valid] @ np.maximum(c + _shift(A[~valid], c, a), 0) - 1))
        best = min((1e-1, 1e-2, 1e-3), key=error)
    return Q @ np.maximum(c + _shift(A, c, best), 0)


def _shift(A, c, a):
    from sklearn.linear_model import Ridge

    return Ridge(alpha=a * len(A), fit_intercept=False).fit(A, 1 - c * A.sum(1)).coef_


def matrix_completion(n, P, w, I, K, at, seed, rank=5):
    """Low-rank completion of the squared costs."""
    r = np.random.default_rng(seed)
    V = np.zeros((n, n), bool)
    V[P[:, 0], P[:, 1]] = V[P[:, 1], P[:, 0]] = True
    np.fill_diagonal(V, True)
    Y = np.zeros((n, n))
    Y[P[:, 0], P[:, 1]] = Y[P[:, 1], P[:, 0]] = w**2
    s = Y.max()
    Y /= s
    A = r.standard_normal((n, rank)) * 0.1 + 0.3
    B = A.copy()
    for _ in range(40):
        for S, T, v, y in ((A, B, V, Y), (B, A, V.T, Y.T)):
            for i in range(n):
                q = v[i]
                S[i] = np.linalg.solve(T[q].T @ T[q] + 0.05 * np.eye(rank), T[q].T @ y[i, q])
    Z = A @ B.T
    Z = np.sqrt(np.maximum((Z + Z.T) / 2, 0) * s)[I, K]
    Z = np.maximum(Z, 1e-3 * w.mean())
    return scale(Z[at], w) * Z


def triangle_inequality(Y, row, count, I, K):
    """Mean of the two bounds from complete rows of the table for count reference distributions with mean positions Y."""
    D = cdist(Y, Y)
    c = [int(D.sum(1).argmin())]
    while len(c) < count:
        c.append(int(D[:, c].min(1).argmax()))
    D = np.stack([row(i) for i in c])
    return (0.5 * ((D[:, :, None] + D[:, None]).min(0) + np.abs(D[:, :, None] - D[:, None]).max(0)))[I, K]


def ridge(Z, y, grid=np.logspace(-4, 3, 22)):
    """Ridge regression of y on the columns of Z with an intercept. The penalty minimizes the leave-one-out error."""
    m, sd = Z.mean(0), Z.std(0) + 1e-9
    X = (Z - m) / sd
    n = len(y)
    u, s, vt = np.linalg.svd(X, full_matrices=False)
    r = y - y.mean()
    best = None
    for a in grid:
        k = s**2 / (s**2 + a)
        H = (u**2) @ k + 1 / n
        e = (r - u @ (k * (u.T @ r))) / np.maximum(1 - H, 1e-6)
        v = np.mean(np.abs(np.expm1(e)))
        if best is None or v < best[0]:
            best = (v, vt.T @ (s / (s**2 + a) * (u.T @ r)))
    return lambda Q: y.mean() + ((Q - m) / sd) @ best[1]


def fitted_costs(M, C, X, A, F, P, w, selection, row):
    """Estimates of all pairs from the solved pairs P with the costs w. A and F: approximate costs and sliced quantities.
    row(i): costs between the distribution i and all distributions, for the triangle inequality."""
    n = len(M)
    I, K = np.triu_indices(n, 1)
    position = {(i, j): t for t, (i, j) in enumerate(zip(I, K))}
    at = np.array([position[min(a, b), max(a, b)] for a, b in P])
    R = {k: scale(D[at], w) * D for k, D in A.items()}
    R["sliced regression"] = sliced_regression(F, at, w)
    R["supervised tree"] = supervised_tree(M, C, I, K, at, w)
    R["matrix completion"] = matrix_completion(n, P, w, I, K, at, selection)
    R["triangle inequality"] = triangle_inequality(M @ X, row, max(1, len(P) // n), I, K)
    R["learned embedding"] = _embedding(M, X, P, w, selection)[I, K]
    return R


def _embedding(M, X, P, w, seed, steps=1500):
    """Network that maps distributions to points whose distances match the solved costs (Courty and others 2018)."""
    import jax, jax.numpy as jn, optax

    d = min(X.shape[1], 32)
    m = M.shape[1]
    H = np.c_[M @ X[:, :d] / X.std(), M * np.sqrt(m) / 3].astype(np.float32)
    H = jn.asarray((H - H.mean(0)) / (H.std() + 1e-9))
    k = jax.random.split(jax.random.PRNGKey(seed), 6)
    h = [H.shape[1], 128, 128, 64]
    th = [(jax.random.normal(k[i], (h[i], h[i + 1])) / np.sqrt(h[i]), jn.zeros(h[i + 1])) for i in range(3)]
    sc = w.mean()
    y = jn.asarray(w / sc, jn.float32)
    a, b = jn.asarray(P[:, 0]), jn.asarray(P[:, 1])

    def net(t, x):
        for i, (A, c) in enumerate(t):
            x = x @ A + c
            x = jax.nn.silu(x) if i < 2 else x
        return x

    def loss(t):
        z = net(t, H)
        q = jn.sqrt(((z[a] - z[b]) ** 2).sum(1) + 1e-9)
        return ((q / y - 1) ** 2).mean() + 1e-5 * sum((A**2).sum() for A, _ in t)

    op = optax.adam(optax.cosine_decay_schedule(3e-3, steps))
    s = op.init(th)

    @jax.jit
    def step(t, s):
        g = jax.grad(loss)(t)
        u, s = op.update(g, s)
        return optax.apply_updates(t, u), s

    for _ in range(steps):
        th, s = step(th, s)
    z = np.asarray(net(th, H), float)
    return cdist(z, z) * sc


def meta_ot(M, C, seed=0, steps=1000, batch=32, width=512, eps=0.02):
    """Network that predicts prices for a pair (discrete case of Meta OT): three hidden layers, entropic dual objective on
    random pairs. The value of the predicted prices after a c-transform is the raw estimate."""
    import jax, jax.numpy as jn, optax

    n, m = M.shape
    Cn = jn.asarray(C / C.mean(), jn.float32)
    A = jn.asarray(M, jn.float32)
    lg = jn.log(jn.maximum(A, 1e-12))
    k = jax.random.split(jax.random.PRNGKey(seed), 6)
    h = [2 * m, width, width, width, m]
    th = [
        (jax.random.normal(k[i], (h[i], h[i + 1])) * np.sqrt(2 / h[i]) * (0.1 if i == 3 else 1), jn.zeros(h[i + 1]))
        for i in range(4)
    ]

    def net(t, a, b):
        x = jn.concatenate([a, b], -1) * m
        for i, (W, c) in enumerate(t):
            x = x @ W + c
            x = jax.nn.relu(x) if i < 3 else x
        return x

    def loss(t, i, j):
        f = net(t, A[i], A[j])
        g = -eps * jax.scipy.special.logsumexp((f[:, :, None] - Cn[None]) / eps + lg[i][:, :, None], axis=1)
        return -((f * A[i]).sum(1) + (g * A[j]).sum(1)).mean()

    op = optax.chain(optax.clip_by_global_norm(1.0), optax.adam(1e-3))
    s = op.init(th)

    @jax.jit
    def step(t, s, i, j):
        v, g = jax.value_and_grad(loss)(t, i, j)
        u, s = op.update(g, s)
        return optax.apply_updates(t, u), s, v

    r = np.random.default_rng(seed)
    for _ in range(steps):
        i, j = r.integers(0, n, (2, batch))
        th, s, v = step(th, s, i, j)
    I, K = np.triu_indices(n, 1)
    o = np.empty(len(I))
    f1 = jax.jit(lambda i, j: net(th, A[i], A[j]))
    for a in range(0, len(I), 512):
        i, j = I[a : a + 512], K[a : a + 512]
        q = np.asarray(f1(i, j), float)
        g = np.stack([(C / C.mean() - x[:, None]).min(0) for x in q])
        f = np.stack([(C / C.mean() - y[None]).min(1) for y in g])
        o[a : a + 512] = (f * M[i]).sum(1) + (g * M[j]).sum(1)
    return np.maximum(o * C.mean(), 1e-9 * C.mean())


def sinkhorn_costs(M, C, reg=0.02, it=200):
    """Costs of the plans of entropic transport for all pairs."""
    n = len(M)
    I, K = np.triu_indices(n, 1)
    G = np.exp(-C / (reg * C[C > 0].mean())).astype(np.float64)
    GC = G * C
    S = np.zeros((n, n))
    for i in range(n - 1):
        j = np.arange(i + 1, n)
        b = M[j].T + 1e-14
        a = M[i][:, None] + 1e-14
        v = np.ones_like(b)
        for _ in range(it):
            u = a / (G @ v + 1e-300)
            v = b / (G.T @ u + 1e-300)
        S[i, j] = (u * (GC @ v)).sum(0)
    return S[I, K]
