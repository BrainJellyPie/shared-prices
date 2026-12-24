"""Public collections of distributions on common places. Every collection is downloaded at its first use, prepared and stored
in data/prepared."""

import os, sys, io, re, csv, json, gzip, time, urllib.request
import numpy as np, pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")
PREP = os.path.join(DATA, "prepared")
os.makedirs(PREP, exist_ok=True)


def get(url, name, tries=4, rng=None):
    p = os.path.join(DATA, name)
    if os.path.exists(p):
        return p
    for k in range(tries):
        try:
            h = {"User-Agent": "shared-prices"}
            if rng:
                h["Range"] = f"bytes=0-{rng}"
            b = urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=600).read()
            break
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(3 * (k + 1))
    with open(p + ".part", "wb") as f:
        f.write(b)
    os.replace(p + ".part", p)
    return p


HF = "https://huggingface.co/datasets/"
TS = "https://raw.githubusercontent.com/laiguokun/multivariate-time-series-data/master/"
UCI = "https://archive.ics.uci.edu/static/public/{0}/data.csv"


# ------------------------------------------------------------------ geometry
def euclid(X, Y=None):
    from scipy.spatial.distance import cdist

    D = cdist(X, X if Y is None else Y)
    if Y is None:
        D = (D + D.T) / 2
        np.fill_diagonal(D, 0)
    return D


def grid(h, w):
    y, x = np.mgrid[:h, :w]
    return np.c_[y.ravel(), x.ravel()].astype(float)


def sphere(lat, lon):
    """Great-circle distances in kilometers."""
    a, o = np.radians(lat), np.radians(lon)
    v = np.c_[np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)]
    D = 6371 * 2 * np.arcsin(np.clip(euclid(v) / 2, 0, 1))
    return D


def norm(M):
    M = np.maximum(np.asarray(M, float), 0)
    return M / M.sum(1, keepdims=True)


def used(M, G):
    u = M.sum(0) > 0
    return M[:, u], G[u]


def kmeans(Z, k, seed=0, n=20000):
    from sklearn.cluster import MiniBatchKMeans, KMeans

    r = np.random.default_rng(seed)
    Z = Z[r.permutation(len(Z))[:n]]
    return (
        KMeans(k, n_init=1, random_state=seed)
        if k * len(Z) < 4e6
        else MiniBatchKMeans(k, n_init=1, batch_size=4096, max_iter=30, random_state=seed)
    ).fit(Z)


# ------------------------------------------------------------------ sources
def arff(did):
    """OpenML table as numbers, constant columns removed."""
    p = os.path.join(DATA, f"oml_{did}.npz")
    if os.path.exists(p):
        z = np.load(p)
        return z["X"].astype(float), z["y"].astype(str)
    d = json.loads(open(get(f"https://www.openml.org/api/v1/json/data/{did}", f"oml_{did}.json")).read())[
        "data_set_description"
    ]
    t = (
        open(
            get(f"https://www.openml.org/data/v1/download/{d['file_id']}", f"oml_{did}.arff"),
            encoding="utf8",
            errors="replace",
        )
        .read()
        .splitlines()
    )
    names = [
        re.match(r"@attribute\s+('[^']*'|\"[^\"]*\"|\S+)", l.strip(), re.I).group(1).strip("'\"")
        for l in t
        if l.strip().lower().startswith("@attribute")
    ]
    k = next(i for i, l in enumerate(t) if l.strip().lower().startswith("@data"))
    rows = [
        r
        for r in csv.reader([l for l in t[k + 1 :] if l.strip() and l[0] != "%"], quotechar="'")
        if len(r) == len(names)
    ]
    D = pd.DataFrame(rows, columns=names)
    y = d["default_target_attribute"].split(",")[0].strip('"')
    X = D.drop(columns=[y]).apply(pd.to_numeric, errors="coerce")
    X = X.fillna(X.median()).to_numpy(float)
    X = X[:, X.std(0) > 1e-12]
    np.savez(p, X=X.astype(np.float32), y=D[y].astype(str).to_numpy().astype("U"))
    return X, D[y].astype(str).to_numpy()


def images(url, name, n, r, mode="L"):
    import pyarrow.parquet as pq
    from PIL import Image

    t = pq.read_table(get(url, name)).to_pandas()
    i = r.permutation(len(t))[:n]
    c = [k for k in t if k in ("image", "img")][0]
    l = [k for k in t if "label" in k][0]
    return (
        np.stack([np.asarray(Image.open(io.BytesIO(t[c].iloc[k]["bytes"])).convert(mode), float) for k in i]),
        t[l].iloc[i].to_numpy(),
    )


IMG = {
    "digits": (HF + "ylecun/mnist/resolve/main/mnist/test-00000-of-00001.parquet", "mnist.parquet"),
    "clothing": (
        HF + "zalando-datasets/fashion_mnist/resolve/main/fashion_mnist/test-00000-of-00001.parquet",
        "fashion.parquet",
    ),
    "cursive Japanese": (HF + "tanganke/kmnist/resolve/main/kmnist/test-00000-of-00001.parquet", "kmnist.parquet"),
}
SKETCH = [
    "airplane",
    "apple",
    "bicycle",
    "butterfly",
    "cat",
    "fish",
    "flower",
    "house",
    "key",
    "star",
    "tree",
    "umbrella",
]


def windows(Z, L, n, r, k=150):
    """Windows of a multichannel record as distributions over k typical states."""
    from sklearn.preprocessing import StandardScaler

    Z = np.clip(np.nan_to_num(StandardScaler().fit_transform(Z)), -5, 5)
    km = kmeans(Z, k, n=8000)
    l = km.predict(Z)
    s = np.sort(r.permutation((len(Z) - 1) // L)[:n]) * L
    return norm(np.stack([np.bincount(l[a : a + L], minlength=k) for a in s])), euclid(km.cluster_centers_), s


def text(n, r, V, minw, split=("test",)):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.decomposition import TruncatedSVD

    T = [
        json.loads(l)
        for s in split
        for l in open(get(HF + f"SetFit/20_newsgroups/resolve/main/{s}.jsonl", f"news20_{s}.jsonl"), encoding="utf8")
    ]
    T = [t for t in T if len(t["text"]) > 400]
    cv = CountVectorizer(
        stop_words="english", min_df=15 if V <= 1000 else 5, max_df=0.3, max_features=V, token_pattern="[a-zA-Z]{4,}"
    )
    X = cv.fit_transform([t["text"] for t in T]).tocsr()
    B = (X > 0).astype(float)
    co = np.asarray((B.T @ B).todense())
    np.fill_diagonal(co, 0)
    p = co.sum(0) / co.sum()
    pm = np.maximum(np.log(np.maximum(co / co.sum(), 1e-12) / np.outer(p, p)), 0)
    U = TruncatedSVD(50, random_state=0).fit_transform(pm)
    U /= np.linalg.norm(U, axis=1, keepdims=True) + 1e-9
    k = np.where(np.asarray((X > 0).sum(1)).ravel() >= minw)[0]
    i = r.permutation(k)[:n]
    return norm(X[i].toarray()), euclid(U), np.array([T[j]["label_text"] for j in i])


def rain(f):
    """Monthly rainfall of the globe (GPCP 2.3), cells of 2.5 f degrees."""
    import netCDF4

    d = netCDF4.Dataset(get("https://psl.noaa.gov/thredds/fileServer/Datasets/gpcp/precip.mon.mean.nc", "gpcp.nc"))
    P = np.asarray(d["precip"][:].filled(np.nan), float)
    lat, lon = np.asarray(d["lat"][:], float), np.asarray(d["lon"][:], float)
    t, h, w = P.shape
    A = (np.cos(np.radians(lat))[None, :, None] * P).reshape(t, h // f, f, w // f, f).sum((2, 4))
    LA, LO = np.meshgrid(lat.reshape(-1, f).mean(1), lon.reshape(-1, f).mean(1), indexing="ij")
    day = pd.Timestamp("1800-01-01") + pd.to_timedelta(np.asarray(d["time"][:], float), unit="D")
    return norm(A.reshape(t, -1)), np.c_[LA.ravel(), LO.ravel()], np.array([x.strftime("%Y-%m") for x in day])


def quakes(k):
    """Earthquakes of magnitude 5 and above per month (USGS)."""
    p = os.path.join(DATA, "quakes.csv")
    if not os.path.exists(p):
        o = [
            pd.read_csv(
                io.BytesIO(
                    urllib.request.urlopen(
                        f"https://earthquake.usgs.gov/fdsnws/event/1/query?format=csv&starttime={y}-01-01&endtime={y + 5}-01-01&minmagnitude=5&orderby=time-asc",
                        timeout=300,
                    ).read()
                ),
                usecols=["time", "latitude", "longitude", "mag"],
            )
            for y in range(1976, 2026, 5)
        ]
        pd.concat(o).to_csv(p, index=False)
    q = pd.read_csv(p)
    a, o = np.radians(q.latitude), np.radians(q.longitude)
    v = np.c_[np.cos(a) * np.cos(o), np.cos(a) * np.sin(o), np.sin(a)]
    km = kmeans(v, k)
    c = km.cluster_centers_
    c = c / np.linalg.norm(c, axis=1, keepdims=True)
    l = km.predict(v)
    mo = q.time.str[:7]
    u, j = np.unique(mo, return_inverse=True)
    M = np.zeros((len(u), k))
    np.add.at(M, (j, l), 1)
    return norm(M), np.c_[np.degrees(np.arcsin(c[:, 2])), np.degrees(np.arctan2(c[:, 1], c[:, 0]))], u


def cells(k, least=100):
    """Cells of 237 gene perturbations (Norman and others 2019) over k typical expression states."""
    p = os.path.join(PREP, "norman_pca.npz")
    if not os.path.exists(p):
        import h5py, scipy.sparse as sp
        from sklearn.decomposition import TruncatedSVD

        f = h5py.File(
            get("https://zenodo.org/records/13350497/files/NormanWeissman2019_filtered.h5ad?download=1", "norman.h5ad"),
            "r",
        )
        X = f["X"]
        kind = sp.csc_matrix if "csc" in str(X.attrs.get("encoding-type", "")) else sp.csr_matrix
        X = kind(
            (X["data"][:].astype(np.float32), X["indices"][:], X["indptr"][:]), shape=tuple(X.attrs["shape"])
        ).tocsr()
        g = f["obs"]["perturbation"]
        g = g["categories"][:].astype(str)[g["codes"][:]] if isinstance(g, h5py.Group) else g[:].astype(str)
        s = np.asarray(X.sum(1)).ravel()
        X = sp.diags((1e4 / np.maximum(s, 1)).astype(np.float32)) @ X
        X.data = np.log1p(X.data)
        m = np.asarray(X.mean(0)).ravel()
        v = np.asarray(X.multiply(X).mean(0)).ravel() - m**2
        b = np.digitize(m, np.quantile(m[m > 0], np.linspace(0, 1, 21)))
        z = np.zeros(len(m))
        for q in np.unique(b):
            i = b == q
            z[i] = (v[i] - v[i].mean()) / (v[i].std() + 1e-9)
        z[m < 0.02] = -9
        h = np.argsort(-z)[:2000]
        Y = X[:, h].tocsc()
        sd = np.sqrt(np.maximum(v[h], 1e-6))
        Y = (Y @ sp.diags(1 / sd)).toarray()
        Y -= Y.mean(0)
        np.clip(Y, -10, 10, out=Y)
        P = TruncatedSVD(40, random_state=0).fit_transform(Y)
        np.savez(p, P=P.astype(np.float32), g=g.astype("U"))
    z = np.load(p)
    P, g = z["P"].astype(float), z["g"]
    km = kmeans(P, k, n=40000)
    l = km.predict(P)
    u, j = np.unique(g, return_inverse=True)
    M = np.zeros((len(u), k))
    np.add.at(M, (j, l), 1)
    q = M.sum(1) >= least
    return norm(M[q]), euclid(km.cluster_centers_), u[q], km.cluster_centers_


def shapes(n, r, side):
    """Object shapes of ModelNet40 as occupancy of a cube."""
    import pyarrow.parquet as pq

    t = pq.read_table(
        get(
            HF + "jxie/modelnet40-2048/resolve/main/data/test-00000-of-00001-baa2ae7c6a5df7e0.parquet",
            "modelnet_test.parquet",
        )
    ).to_pandas()
    i = r.permutation(len(t))[:n]
    c = [k for k in t if k not in ("label", "labels")][0]
    o = []
    for k in i:
        x = np.stack(t[c].iloc[k]).astype(float)[:, :3]
        x = x - x.mean(0)
        x /= np.linalg.norm(x, axis=1).max()
        b = np.minimum(((x + 1) / 2 * side).astype(int), side - 1)
        o.append(np.bincount(b @ np.array([side * side, side, 1]), minlength=side**3))
    z = np.indices((side,) * 3).reshape(3, -1).T.astype(float)
    M, G = used(np.array(o, float), z)
    return norm(M), euclid(G), t["label"].iloc[i].to_numpy()


def tweets(n, r):
    """Tweets with word vectors, the test case of tree distances in Yamada and others 2022."""
    d = np.load(
        get("https://raw.githubusercontent.com/oist/treeOT/main/dataset/twitter.npz", "twitter.npz"), allow_pickle=True
    )
    X, A = d["X"][0], d["A"][0]
    i = r.permutation(len(X))[: 3 * n]
    o = [(np.asarray(X[k]).T, np.asarray(A[k], float).ravel()) for k in i]
    o = [q for q in o if len(q[1]) >= 4][:n]
    V, j = np.unique(np.concatenate([q[0] for q in o]).round(6), axis=0, return_inverse=True)
    j = np.asarray(j).ravel()
    M = np.zeros((len(o), len(V)))
    a = 0
    for t, q in enumerate(o):
        np.add.at(M[t], j[a : a + len(q[1])], q[1])
        a += len(q[1])
    return norm(M), euclid(V), None


# ------------------------------------------------------------------ collections
def _make(name, n, seed):
    r = np.random.default_rng(seed + 77)
    if name == "small digits":
        from sklearn.datasets import load_digits

        d = load_digits()
        i = r.permutation(len(d.data))[:n]
        return norm(d.data[i]), euclid(grid(8, 8)), d.target[i]
    if name == "handwriting":
        X, y = arff(1501)
        i = r.permutation(len(X))[:n]
        return norm(X[i, :256]), euclid(grid(16, 16)), y[i]
    if name in ("digits", "cursive Japanese"):
        X, y = images(*IMG[name], n, r)
        M, G = used(X.reshape(n, -1), grid(28, 28))
        return norm(M), euclid(G), y
    if name == "clothing":
        X, y = images(*IMG[name], n, r)
        M, G = used(X.reshape(n, 14, 2, 14, 2).mean((2, 4)).reshape(n, -1), grid(14, 14))
        return norm(M), euclid(G), y
    if name == "large digits":
        from scipy.ndimage import zoom

        X, y = images(*IMG["digits"], n, r)
        X = np.stack([np.maximum(zoom(x, 2, order=1), 0) for x in X])
        M, G = used(X.reshape(n, -1), grid(56, 56))
        return norm(M), euclid(G) / 2, y
    if name == "sketches":
        o, y = [], []
        for s in SKETCH:
            b = open(
                get(
                    f"https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{s}.npy",
                    f"sketch_{s}.bin",
                    rng=128 + 784 * 400,
                ),
                "rb",
            ).read()
            k = b.index(b"\n") + 1
            x = np.frombuffer(b[k : k + 784 * 300], np.uint8).reshape(-1, 784)
            o.append(x)
            y += [s] * len(x)
        X = np.concatenate(o).astype(float)
        i = r.permutation(len(X))[:n]
        M, G = used(X[i], grid(28, 28))
        return norm(M), euclid(G), np.array(y)[i]
    if name == "photo colors":
        from cielab import rgb2lab

        X, y = images(
            HF + "uoft-cs/cifar10/resolve/main/plain_text/test-00000-of-00001.parquet",
            "cifar10_test.parquet",
            n,
            r,
            "RGB",
        )
        L = rgb2lab(X.reshape(-1, 3) / 255)
        km = kmeans(L, 400)
        l = km.predict(L).reshape(n, -1)
        return norm(np.stack([np.bincount(q, minlength=400) for q in l])), euclid(km.cluster_centers_), y
    if name == "news":
        return text(n, r, 700, 20)
    if name == "large news":
        return text(n, r, 3000, 40, ("test", "train"))
    if name == "tweets":
        return tweets(n, r)
    if name == "shapes":
        return shapes(n, r, 12)
    if name == "large shapes":
        return shapes(n, r, 20)
    if name in ("rainfall", "large rainfall"):
        M, P, t = rain(4 if name == "rainfall" else 2)
        i = np.sort(r.permutation(len(M))[:n])
        return M[i], sphere(*P.T), t[i]
    if name in ("earthquakes", "large earthquakes"):
        M, P, t = quakes(600 if name == "earthquakes" else 1500)
        i = np.sort(r.permutation(len(M))[:n])
        return M[i], sphere(*P.T), t[i]
    if name in ("gene perturbations", "large gene perturbations"):
        M, C, g, _ = cells(500 if name == "gene perturbations" else 2000)
        i = np.sort(r.permutation(len(M))[:n])
        return M[i], C, g[i]
    if name == "daily load":
        e = np.loadtxt(gzip.open(get(TS + "electricity/electricity.txt.gz", "elec.gz")), delimiter=",")
        j, d = r.integers(0, e.shape[1], n * 3), r.integers(0, len(e) // 24, n * 3)
        M = np.stack([e[24 * a : 24 * a + 24, b] for a, b in zip(d, j)])
        M = M[(M > 0).sum(1) > 12][:n]
        h = np.arange(24.0)
        D = np.abs(h[:, None] - h[None])
        return norm(M), np.minimum(D, 24 - D), None
    if name == "road traffic":
        return windows(
            np.sqrt(
                np.loadtxt(
                    gzip.open(get(TS + "traffic/traffic.txt.gz", "traffic.gz")),
                    delimiter=",",
                    usecols=range(0, 860, 43),
                )
            ),
            72,
            n,
            r,
        )
    if name == "robot walks":
        return windows(arff(1497)[0], 35, n, r)
    if name == "gestures":
        return windows(arff(4538)[0], 60, n, r)
    if name == "transformer":
        return windows(
            pd.read_csv(
                get("https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTm1.csv", "ETTm1.csv")
            )
            .iloc[:, 1:]
            .values,
            300,
            n,
            r,
        )
    uci = lambda i: pd.read_csv(get(UCI.format(i), f"uci_{i}.csv"), low_memory=False, na_values="?")
    if name == "Beijing air":
        d = uci(381).dropna()
        return windows(np.c_[d[["DEWP", "TEMP", "PRES"]], np.log1p(d["Iws"]), np.log1p(d["pm2.5"])], 48, n, r)
    if name == "Italian air":
        d = uci(360).apply(pd.to_numeric, errors="coerce").replace(-200, np.nan).ffill().bfill()
        return windows(d[[k for k in d if k.startswith("PT08") or k in ("T", "RH", "AH", "C6H6(GT)")]].values, 60, n, r)
    if name == "gas turbine":
        return windows(
            uci(551).apply(pd.to_numeric, errors="coerce").dropna(axis=1, how="all").dropna().values, 120, n, r
        )
    if name == "house climate":
        return windows(
            uci(374)
            .drop(columns=["date", "rv1", "rv2"], errors="ignore")
            .apply(pd.to_numeric, errors="coerce")
            .dropna()
            .values,
            100,
            n,
            r,
        )
    if name == "city power":
        return windows(uci(849).iloc[:, 1:].values, 144, n, r)
    if name == "steel plant":
        return windows(uci(851).select_dtypes("number").values, 96, n, r)
    if name == "household power":
        p = os.path.join(DATA, "house_h.csv")
        if not os.path.exists(p):
            d = uci(235)
            t = pd.to_datetime(d.Date + " " + d.Time, dayfirst=True)
            d.drop(columns=["Date", "Time"]).astype(float).set_index(t).resample("h").mean().dropna().to_csv(p)
        return windows(pd.read_csv(p, index_col=0).values, 168, n, r)
    raise KeyError(name)


TUNING = ["small digits", "handwriting", "news", "robot walks", "gas turbine"]
TEST = [
    "digits",
    "cursive Japanese",
    "sketches",
    "clothing",
    "photo colors",
    "shapes",
    "tweets",
    "gene perturbations",
    "gestures",
    "rainfall",
    "earthquakes",
    "Beijing air",
    "Italian air",
    "house climate",
    "daily load",
    "transformer",
    "city power",
    "household power",
    "steel plant",
    "road traffic",
]


def load(name, n=150, seed=1):
    """Distributions (rows), distances between places, labels. Duplicates are removed."""
    p = os.path.join(PREP, f"{name.replace(' ', '_')}_{n}_{seed}.npz")
    if not os.path.exists(p):
        M, C, y = _make(name, n, seed)
        _, i = np.unique(M.round(12), axis=0, return_index=True)
        i = np.sort(i)
        y = np.zeros(len(M)) if y is None else np.asarray(y)
        np.savez_compressed(p, M=M[i], C=C, y=y[i].astype("U"))
    z = np.load(p)
    return z["M"], z["C"], z["y"]
